# @topolab/ot

topolab OT: optimal transport for the browser, Web Workers and Node.js. Exact
earth mover's distance with an optimality certificate, entropic Sinkhorn on the
CPU (f64) and on WebGPU (f32), unbalanced, sliced and one-dimensional
transport, barycenters, Gromov–Wasserstein, and exact distances between
persistence diagrams. A Rust core compiled to WebAssembly behind a typed
TypeScript API.

## Install

```
npm install @topolab/ot
```

## Requirements

- Node.js 20 or later, or a browser with WebAssembly SIMD, bulk memory,
  reference types, multi-value and non-trapping float-to-integer conversion
  (first available together in Chrome 96, Firefox 89 and Safari 16.4; the versions actually tested are listed under
  Platforms tested, and are not minimums).
- WebGPU, only for `GpuSinkhorn` and the experimental `GpuMatmul`. Everything
  else runs on the CPU.
- No runtime dependencies and no bundler for Node: `load()` reads the binary
  from the package's files. In a browser, a bundler that understands
  `new URL(…, import.meta.url)` finds the binary, or you pass its URL to `load`.
- On a page with a Content Security Policy: `'wasm-unsafe-eval'` in
  `script-src` (to compile the WebAssembly), and `worker-src` for a worker's
  script, for example `script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'`.

## Quick start

Call `load()` once, then use the functions. Without an argument it reads
`ot.wasm` next to the package's code: from the file in Node, by `fetch` in a
browser.

```js
import * as ot from "@topolab/ot";

await ot.load();

const x = ot.pointCloud([[0, 0], [1, 0], [0, 1]]);   // { coords: Float64Array, d: 2 }
const y = ot.pointCloud([[1, 1], [2, 0], [0, 2]]);
const a = [1 / 3, 1 / 3, 1 / 3];                     // weights of x
const b = [1 / 3, 1 / 3, 1 / 3];                     // weights of y

const M = ot.pairwiseCost(x, y);                     // 3×3 squared Euclidean costs, row-major
const exact = ot.emd(a, b, M);                       // exact optimal transport
console.log(exact.cost.toFixed(6));                  // '1.333333'
// The LP-duality certificate of the exact result holds:
console.log(ot.emdVerify(a, b, M, exact).ok);        // true

const soft = ot.sinkhorn(a, b, M, { reg: 0.1 });     // entropic transport
console.log(soft.converged, soft.transportCost.toFixed(4));   // true, '1.3334'
```

`load(url)` (in Node a `file:` URL is read from the file), a `Response`, the
bytes or a compiled `WebAssembly.Module` also work, for a binary served from
elsewhere:

```ts
import wasmUrl from "@topolab/ot/ot.wasm?url";  // Vite: the binary's URL in the bundle
await ot.load(wasmUrl);
```

WebGPU Sinkhorn between point clouds (no n×m matrix in memory), in a browser
with WebGPU:

```ts
if (ot.GpuSinkhorn.available) {
  const gpu = await ot.GpuSinkhorn.create();
  const r = await gpu.solve({ x, y, a, b }, { reg: 0.01, tol: 1e-5 });   // f32, d ≤ 4
}
```

In a Web Worker, load once in the worker and post results back: every result is
a plain object of typed arrays, numbers and booleans, so `postMessage` and
`structuredClone` keep all of it. Run large calls in a worker so that a long
synchronous computation does not freeze the page.

### Persistence diagrams

`diagramWasserstein` and `diagramBottleneck` take the flat `[birth, death, …]`
pairs of one homology dimension; `Infinity` marks an essential point. The
diagrams come from [`@topolab/tda`](https://www.npmjs.com/package/@topolab/tda),
which gives the same distances from the same code: for example `ripsPersistence`,
`alphaPersistence`, or `cechPersistence` for Čech complexes, each returning
`pairs` per dimension.

```js
import * as ot from "@topolab/ot";

await ot.load();

const D = [0, 1, 0.2, 0.5];                          // two pairs: (0, 1) and (0.2, 0.5)
const E = [0, 0.8, 0.3, 0.6];
console.log(ot.diagramWasserstein(D, E, { order: 2 }).distance.toFixed(6));   // '0.223607'
console.log(ot.diagramBottleneck(D, E).distance.toFixed(6));                  // '0.200000'
```

## What is implemented

| Solver | Where | Status | Oracle |
|---|---|---|---|
| Pairwise costs (squared Euclidean, Euclidean, Minkowski distance `\|x − y\|_p`) | `ot-core::cost` | stable | SciPy `cdist`; hand-computed |
| Entropic OT: stabilised kernel scaling with absorption ([2](https://topolab.ai/ot/docs/references/#schmitzer-2019)) and safeguarded over-relaxation ([3](https://topolab.ai/ot/docs/references/#thibault-et-al-2021)) by default, log-domain fallback, ε-scaling for large cost spread / ε, Sinkhorn–Knopp method, half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018) | `ot-core::sinkhorn` | stable | POT `sinkhorn(method='sinkhorn_log')`, `sinkhorn2`; closed forms |
| Exact OT (transportation LP) by network simplex; square problems with equal masses (n ≤ 512) first as assignments (shortest augmenting paths ([8](https://topolab.ai/ot/docs/references/#jonker-and-volgenant-1987))), returned with an exact optimality certificate | `ot-core::emd` | stable | POT `emd`; LP-duality certificate on random instances; brute force and exact integer optima |
| 1-D closed form (`W_p^p`) and sliced Wasserstein | `ot-core::one_d` | stable | POT `wasserstein_1d`, `sliced_wasserstein_distance`; exact EMD on 1-D inputs |
| KL-unbalanced Sinkhorn (same stabilised kernel, over-relaxed) | `ot-core::unbalanced` | stable | POT `sinkhorn_unbalanced` |
| Fixed-support entropic barycenters (IBP on stabilised kernels, over-relaxed); debiased variant ([28](https://topolab.ai/ot/docs/references/#janati-cuturi-and-gramfort-2020)) (log domain) | `ot-core::barycenter` | stable (plain IBP) / **experimental** (`debiased=true`) | POT `bregman.barycenter` for plain IBP; log-domain IBP; symmetry tests; debiased: 15 accepted small-support POT references, unresolved cases kept, not under the 1e-7 POT claim |
| Entropic Gromov–Wasserstein (f32 gradient products for the early outer steps, f64 to the tolerance) | `ot-core::gromov` | experimental | POT `entropic_gromov_wasserstein` (same init); 12 full plans with three shared initial plans; all-f64 run |
| Persistence-diagram distances: exact `W_q` (`L_p` ground metric, `q ≥ 1`) and exact bottleneck, essential points matched by kind | `ot-core::persistence` | stable | GUDHI `wasserstein_distance` (POT exact) and `bottleneck_distance(e=0)`, Hera bottleneck (δ=0), brute force over partial matchings; metric axioms (proptest) |
| LP-duality certificate of an exact result (`emdVerify`): feasibility relative to the total mass, complementary slackness and dual feasibility with tolerances scaled by the costs the plan moves | `ot-core::certificate` | stable | recorded verdicts and messages; a second implementation in JavaScript on 20,000 random results |
| Reproducible unit directions on the sphere (`randomDirections`): xoshiro128** ([19](https://topolab.ai/ot/docs/references/#blackman-and-vigna-2021)), the disc-to-sphere map ([21](https://topolab.ai/ot/docs/references/#marsaglia-1972)) (d = 3), polar-method normals ([22](https://topolab.ai/ot/docs/references/#marsaglia-and-bray-1964)) (d ≥ 4), fdlibm's logarithm ([23](https://topolab.ai/ot/docs/references/#sun-microsystems-1993)), reproducible bit for bit from a seed | `ot-core::directions` | stable | a recorded output, bit for bit; the reference xoshiro128** stream |
| **WebGPU** log-domain Sinkhorn, on-the-fly cost, O(n+m) memory, unbalanced + over-relaxation knobs | `packages/ot-wasm/gpu` | stable (d ≤ 4, f32) | f64 CPU solver (parity scenarios in headless Chrome) |
| **WebGPU** tiled matrix product `GpuMatmul` (GW gradient building block): small host-array products in wasm, resident products on the GPU; imported from `@topolab/ot/experimental`, not the root | `packages/ot-wasm/gpu/matmul.ts`, `ot-core::linalg` | experimental (f32) | f64 product, ≤ 1e-6 relative to the largest entry, on both paths |

Stable means part of the API that this package intends to keep: a change to it
is listed in [CHANGELOG.md](CHANGELOG.md). Experimental means it may change or go away in
any release. The label, not the entry point, tells which is which:
`entropicGromovWasserstein` and `barycenter`'s `debiased: true` are experimental and are
exported from the root, while the `@topolab/ot/experimental` entry holds
the GPU matrix product only. Diagnostic fields of `CapacityDetails` are marked
`@internal` in the type declarations and are not part of the stable API.

## Speed

Measured on one Apple M2 Ultra (macOS, arm64), one numerical thread, with the
wasm of a pre-release build (source commit 96a78bc) running in Node 24, on
2026-10-20, with baselines re-measured on 2026-10-21; the 0.2.0 build was not
measured. Every time is the median of five interleaved rounds. "Faster" and
"slower" compare with the best measured configuration of each other package:
its documented options, alternative algorithms and APIs, chosen by measuring
at each size (the choices are not certified exhaustive). A whole-pipeline
ratio is taken only against a package whose every stage gives the same
checked output; each stage ratio has its own best measured baseline. Two
sizes were measured per pipeline; larger sizes were not run. These rows say
nothing about other machines, Linux, x86-64, Safari or Firefox, or WebGPU.
All tables, configurations and checks are in the benchmark report.

Optimal transport (the pipeline is the squared Euclidean cost matrix, exact EMD
and Sinkhorn with ε = 0.05 between two uniform point clouds; masses uniform):

| Size | Whole pipeline, versus POT | `emd` stage | `sinkhorn` stage | `pairwiseCost` stage |
|---|---|---|---|---|
| n = 1000, d = 2 | 35.84 ms, 1.9× faster | 2.33× faster than POT | 1.29× faster than Julia | 1.23× slower than OTT-JAX |
| n = 1000, d = 3 | 37.88 ms, 1.87× faster | 1.71× faster than SciPy | 1.27× faster than POT | 1.27× slower than OTT-JAX |
| n = 4000, d = 2 | 691.6 ms, 2.12× faster | 2.48× faster than POT | 1.52× faster than POT | 1.55× slower than OTT-JAX |
| n = 4000, d = 3 | 773.5 ms, 2.12× faster | 2.49× faster than POT | 1.54× faster than POT | 1.63× slower than OTT-JAX |

POT's `emd` at n = 4000, d = 3 reaches the optimum only with its documented
iteration limit raised (the default limit stops before optimality), and it was
timed with the raised limit.

Persistence-diagram distances (full matrices of bottleneck, Wasserstein-1 and
Wasserstein-2 distances between H1 diagrams, L∞ ground norm; the distance code
is shared with `@topolab/tda`, through which the benchmark ran it):

| Size | Whole pipeline, versus GUDHI with CGAL bottleneck and POT Wasserstein | bottleneck stage | Wasserstein-1 stage | Wasserstein-2 stage |
|---|---|---|---|---|
| 50 diagrams | 393.4 ms, 5.35× faster | 21.8× faster | 2.67× faster | 2.77× faster |
| 200 diagrams | 6521 ms, 5.29× faster | 21.4× faster | 2.53× faster | 2.74× faster |

The WebGPU Sinkhorn and the other solvers (unbalanced, barycenter, sliced,
Gromov–Wasserstein) have no reviewed speed measurement, so this README gives no
speed for them.

## Accuracy

Each solver is compared with an independent reference on recorded cases, and
the comparison is finite: it shows agreement on those cases, not on every
input. CPU solvers other than Gromov–Wasserstein agree with POT within 1e-7
(absolute) on the committed fixtures: plans, costs and barycenters, as an
absolute difference. The persistence-diagram distances agree with GUDHI to 1e-12
relative (`W_q`) and with GUDHI and Hera to 4 ulp (bottleneck). Entropic
Gromov–Wasserstein is experimental and non-convex: its gate is about 1e-4
relative on `cost`, with a shared initial plan. Debiased barycenters
(`debiased: true`) are experimental and are not under the 1e-7 claim. On the
parity scenarios the GPU kernel's transport costs were within 1e-5 relative of
the f64 solver; the parity gate allows 2e-3. [The numerical
contracts](docs/NUMERICAL_CONTRACTS.md) state what each result certifies, the
residuals, the initialization, the experimental scope and the fresh-reference
commands.

## Platforms tested

Every speed figure above, and every test that compares bits, ran on one Apple M2
Ultra (macOS, arm64): Node 24.4, headless Chrome with WebGPU (Metal) for the GPU
parity checks, and Chrome for Testing and Playwright WebKit for the input-size
table below. A linux/amd64 container under Rosetta on the same Mac ran the
package's test suite (`npm run test:rosetta` in the source repository). Not
tested: Windows, Linux on x86-64 hardware (continuous integration is off), Android,
Safari and Firefox on any platform, the iOS Simulator and physical iPhones and
iPads, and GPUs and drivers other than Apple's Metal in Chrome. Results are
bit-for-bit reproducible where a statement says so (`randomDirections`, the
diagram distances); that was checked on arm64 against an x86-64 recording, not on
every platform.

## API

Every function below is a plain call once `load()` has resolved, except
`pointCloud`, which does not need the module. Every computation runs in the
Rust core (wasm) or, for `GpuSinkhorn` and `GpuMatmul`, in WGSL on the GPU;
the TypeScript layer checks arguments and moves typed arrays. Matrices are
row-major flat arrays (`M[i·m + j]`); weights, matrices and values are a
`Float64Array` or an array of numbers; point clouds are `{ coords: Float64Array,
d }` (`d` coordinates per point). A variant is an option, not another function.
Option names follow POT (`reg`, `regM`, `tol`, `maxIter`).

### `@topolab/ot`

| Export | Kind | What it is |
|---|---|---|
| `load` | function | `load(source?)` loads the module; async. Calling it again while a load is in progress or done returns the same promise; a failed load is not kept, so a later call retries. |
| `unload` | function | `unload()` drops the module so that its memory (which wasm never shrinks) can be reclaimed. Results already returned stay valid; functions that need the module throw until the next `load`. |
| `isLoaded` | function | `isLoaded()`: whether a `load` has resolved and no `unload` followed. |
| `version` | function | `version()`: the loaded module's version, equal to the package's. |
| `pointCloud` | function | `pointCloud(rows)`: a point cloud from one array of coordinates per point. |
| `pairwiseCost` | function | `pairwiseCost(x, y, { metric, p })`: the n×m cost matrix between two point clouds; `metric` `"sqeuclidean"` (default), `"euclidean"` or `"minkowski"`, the Minkowski distance `\|x − y\|_p` of SciPy's `cdist` and POT's `ot.dist` (raise it to `p` for the `W_p` ground cost). |
| `sinkhorn` | function | `sinkhorn(a, b, M, { reg, maxIter, tol, epsilonScaling, method, overrelaxation })`: entropic OT. |
| `sinkhornPlan` | function | `sinkhornPlan(a, b, M, f, g, reg)`: the dense entropic plan from the potentials of `sinkhorn` or `sinkhornUnbalanced`. |
| `sinkhornDivergence` | function | `sinkhornDivergence(a, b, MXY, MXX, MYY, { reg, maxIter, tol, epsilonScaling })`: half the Sinkhorn loss, `costXY − ½ costXX − ½ costYY`, from the three sharp Sinkhorn costs `⟨P, C⟩` of the entropic plans. |
| `sinkhornUnbalanced` | function | `sinkhornUnbalanced(a, b, M, { reg, regM, maxIter, tol, epsilonScaling })`: KL-unbalanced entropic OT; `regM` is the marginal penalty (POT's `reg_m`). |
| `emd` | function | `emd(a, b, M, { maxPivots })`: exact OT by network simplex (assignments first for equal masses, n ≤ 512). |
| `emdVerify` | function | `emdVerify(a, b, M, result, { tol })`: the LP-duality certificate of an `emd` result, `{ ok, reason }`. |
| `wasserstein1d` | function | `wasserstein1d(x, y, { a, b, p })`: `W_p^p` on the line, p = 1 by default (POT's `wasserstein_1d`). |
| `slicedWasserstein` | function | `slicedWasserstein(x, y, { a, b, projections, p })`: The sliced Wasserstein estimate SWₚ is the pth root of the mean projected Wₚᵖ over the supplied directions. The default is p = 2. For two unit atoms separated vertically by one unit, the two coordinate directions give SW₂ = 1/√2. (POT's `sliced_wasserstein_distance`). |
| `randomDirections` | function | `randomDirections(count, d, { seed })`: unit directions, uniform on the sphere and reproducible, `count × d`. |
| `barycenter` | function | `barycenter(hists, n, M, weights, { reg, maxIter, tol, debiased })`: fixed-support entropic barycenter (`debiased` is experimental). |
| `entropicGromovWasserstein` | function | `entropicGromovWasserstein(C1, C2, a, b, { reg, maxIter, tol, innerMaxIter, initialPlan })`: entropic Gromov–Wasserstein (experimental), in POT's argument order. |
| `diagramWasserstein` | function | `diagramWasserstein(D, E, { order, internalP })`: exact Wasserstein distance between two persistence diagrams of one homology dimension; `order` is required, `internalP` defaults to `Infinity`. Throws `RangeError` when a distance to the power `order` overflows, or underflows while the diagrams differ. |
| `diagramBottleneck` | function | `diagramBottleneck(D, E)`: exact bottleneck distance between two persistence diagrams of one homology dimension. |
| `GpuSinkhorn` | class | WebGPU entropic OT between point clouds, f32: `GpuSinkhorn.available`, `await GpuSinkhorn.create(device?)`, `await solver.solve({ x, y, a, b }, { reg, maxIter, tol, epsilonScaling, checkEvery, levelSweeps, regM, omega })`. It keeps no buffer between solves, so it has no `dispose`. |
| `LoadSource` | type | What `load` accepts. |
| `PointCloud` | type | `{ coords: Float64Array, d: number }`. |
| `Vec` | type | `Float64Array \| number[]`. |
| `MetricName` | type | The metrics of `pairwiseCost`. |
| `PairwiseCostOptions` | type | Options of `pairwiseCost`. |
| `EntropicOptions` | type | `{ reg, maxIter, tol, epsilonScaling }`, the options of `sinkhornDivergence` and the base of the next two. |
| `SinkhornOptions` | type | Options of `sinkhorn`. |
| `UnbalancedOptions` | type | Options of `sinkhornUnbalanced`. |
| `SinkhornResult` | type | `{ f, g, transportCost, dualValue, marginalError, iterations, converged }`. |
| `SinkhornDivergenceResult` | type | `{ divergence, costXY, costXX, costYY, converged, marginalError, iterations }`. |
| `UnbalancedResult` | type | `{ f, g, transportCost, mass, iterations, converged }`. |
| `EmdOptions` | type | Options of `emd`. |
| `EmdResult` | type | `{ cost, pivots, support, mass, u, v, plan }`. |
| `EmdPlan` | type | What `emdVerify` reads: `{ plan, cost, u, v }` (an `EmdResult`, or one built by hand). |
| `EmdVerifyOptions` | type | Options of `emdVerify`. |
| `EmdVerification` | type | `{ ok, reason }`. |
| `Wasserstein1dOptions` | type | Options of `wasserstein1d`. |
| `SlicedWassersteinOptions` | type | Options of `slicedWasserstein`. |
| `RandomDirectionsOptions` | type | Options of `randomDirections`. |
| `CapacityError` | type | A handled `RangeError` with `code: 'TOO_LARGE'` and `details`. |
| `CapacityDetails` | type | Reservation bytes, input sizes, parameters, memory limits and labelled capacity estimates (see Errors). |
| `BarycenterOptions` | type | Options of `barycenter`. |
| `BarycenterResult` | type | `{ barycenter, iterations, converged, change, residual }`. |
| `EntropicGromovWassersteinOptions` | type | Options of `entropicGromovWasserstein`. |
| `EntropicGromovWassersteinResult` | type | `{ cost, plan, iterations, converged, change, marginalError }`. |
| `DiagramWassersteinOptions` | type | Options of `diagramWasserstein`. |
| `DiagramMatching` | type | `{ distance, matching }`. |
| `GpuSinkhornProblem` | type | `{ x, y, a, b }` for `GpuSinkhorn.solve`. |
| `GpuSinkhornOptions` | type | Options of `GpuSinkhorn.solve`. |
| `GpuSinkhornResult` | type | `{ f, g, transportCost, mass, stoppingResidual, iterations, converged, timeMs }`. |

### `@topolab/ot/experimental`

APIs that may change or go away in any release.

| Export | Kind | What it is |
|---|---|---|
| `GpuMatmul` | class | f32 matrix products on WebGPU, with small host-array products in wasm: `await GpuMatmul.create(device?, { cpuMaxFlops })`, `multiply`, `chain`, `upload`, `product`, `read`, `sync`, `dispose()`; works with `using`. `dispose` frees its buffers and destroys the device if `create` made it. |
| `GpuMatrix` | class | A matrix in GPU memory made by `upload` or `product`: `rows`, `cols`, `dispose()`; works with `using`. |
| `GpuMatmulOptions` | type | Options of `GpuMatmul.create`. |

### `@topolab/ot/ot.wasm`

The WebAssembly binary, for `load(url)` when an app serves it itself.

## Errors

A bad argument throws a `TypeError` (a value of the wrong type) or a
`RangeError` (a value out of range); the message names the parameter as the API
calls it and the values it may take (`regM must be positive (Infinity for
balanced OT), got 0`, `M: expected length 4, got 3`, `maxIter must be an integer
from 0 to 4294967295, got 1.5`). A failure inside the engine
throws an `Error` with the engine's message (the exact solver's pivot guard, a
WebGPU adapter that is missing, a shader that does not compile), and so does a
call that needs the module before `load`. Numbers in a message are spelled as
JavaScript spells them (`String(x)`: `Infinity`, `1e-7`). An unknown option
key is a `TypeError` naming the function and the key (`sinkhorn: unknown option
"maxiter" (did you mean "maxIter"?)`), and so is an unknown key of an input
object, a point cloud `{ coords, d }`, the problem of `GpuSinkhorn.solve`
`{ x, y, a, b }` or the result `emdVerify` checks (`GpuSinkhorn.solve: unknown
key "c" in problem`), and an entry of a number array that is not a number
(`a[1] must be a number, got null`).

### `TOO_LARGE`: input too large for WebAssembly memory

The module's memory is limited (4 GiB in this build, and no single allocation
above 2,147,483,647 bytes). A call whose buffers do not fit does not crash the
page: it throws a `RangeError` with `error.code === 'TOO_LARGE'` and an
`error.details` object (the types are `CapacityError` and `CapacityDetails`).
This is the expected way to learn that an input is too big; test the code, not
the message.

```js
import * as ot from "@topolab/ot";

await ot.load();

const n = 100_000;                                   // a 100,000 × 100,000 cost matrix is 74.5 GiB
const cloud = { coords: new Float64Array(2 * n), d: 2 };
try {
  ot.pairwiseCost(cloud, cloud);
} catch (error) {
  if (error.code !== "TOO_LARGE") throw error;
  console.log(error instanceof RangeError, error.details.function, error.details.phase);   // true, 'pairwiseCost', 'cost matrix'
  console.log(typeof error.details.estimatedMaxInput, error.details.estimateUnit);         // 'number', 'points per side'
}

// The next call works as it is: no load() is needed.
console.log(ot.pairwiseCost(ot.pointCloud([[0, 0]]), ot.pointCloud([[3, 4]]))[0]);          // 25
```

Fields of `error.details`:

| Field | Meaning |
|---|---|
| `function`, `phase` | The call, and the structure being built when memory ran out (`cost matrix`, `transport plan`, `matrix product`, `input-copy`, `output-copy`, `allocator` when the exact structure is unknown). |
| `input`, `parameters` | The sizes and options of the failing call. |
| `requestedBytes` | The buffer capacity that was requested (the total, on a resize); 2,147,483,648, a lower bound, when the message says `at least`. |
| `memoryBytes`, `committedBytes` | Linear memory committed at the failure, including free allocator space. Live usage is unknown. |
| `limitBytes`, `allocationLimitBytes` | The module's maximum memory, and the largest single allocation (2,147,483,647 bytes). |
| `estimatedMaxInput`, `estimateUnit`, `estimatedInputShape`, `estimateMethod` | Where a growth model exists: a rounded-down size to retry in a fresh instance, its unit, the matrix shape and how it was derived. An estimate, not a guarantee. [FIT_ESTIMATES.md](docs/FIT_ESTIMATES.md) lists the law of each function. |
| `capacityEstimate` | A ceiling for one buffer (`maximumElements`), and for `pairwiseCost` the largest equal sample count that fits. Not a whole-input estimate. |
| `capacityReference` | When present, the largest size a benchmark run completed at the stated uniform-data parameters. Not a universal limit. |
| `capacityOverflow`, `alignment`, `elements`, `elementBytes` | Set when the request was refused before the allocator was asked: by a checked size computation, or by Rust's standard library for a buffer whose growth is not checked (`alignment` 0). |

`functionId`, `phaseId`, `recoveryMilliseconds` and `inUseBytes` (always `null`)
are diagnostics for bug reports and are not part of the stable API.

Recovery: the package replaces the failed WebAssembly instance from its
already compiled module, so the next call works without `load()`, and results
returned earlier stay valid. Free large inputs before retrying, retry with fewer
points or smaller matrices (start from `estimatedMaxInput`), or use a
different tool for that size. A trap with no allocation record (not a memory
refusal) is an ordinary `Error` that names the call and carries the original
`WebAssembly.RuntimeError` as its `cause`, again after recovery.

What `TOO_LARGE` cannot cover: the operating system killing the process or tab,
a JavaScript engine ending the page on host heap exhaustion, failing to
allocate the replacement instance itself (then an `Error` says that recovery
failed), and GPU device memory (a `GpuSinkhorn` or `GpuMatmul` buffer above the
device's limit is a `RangeError` without a code). The record is for single-threaded,
unshared-memory builds.

Two limits are not `TOO_LARGE`. `diagramWasserstein` between two diagrams with
`(n + 1)(m + 1)` cost entries above 16,777,216 (128 MiB of f64 costs, about
4,096 finite points per side) throws a `RangeError` without a code, before the
matrix is allocated; its message gives the count and the limit, and says to use
fewer points or `diagramBottleneck`. Diagrams with only essential points or only
one side do not build that matrix. And `GpuSinkhorn.solve`
rejects with a `RangeError`, before it allocates a GPU buffer, input that f32
cannot represent (see Precision).

### Behaviour worth knowing

- Balanced CPU `sinkhorn` reports `converged: true` exactly when its finite
  reported L1 `marginalError` is at most `tol` and `transportCost` and `dualValue` are
  finite (a cost that overflows is not a result). Failed full residual checks
  continue within the iteration budget. `tol: 0` requires an evaluated
  floating-point zero, not proof of exact real feasibility. The marginal-error check uses
  the plan reconstructed from exported potentials, with sequential marginal
  sums; see the numerical contracts.
- With over-relaxation (the default) and a cost spread below 1500 ε, `sinkhorn`
  first runs at the target ε from zero, without the ε-scaling levels. When that
  stalls (the marginal error does not halve over 50 sweeps), it starts again
  from zero on the ε-scaling schedule, within the same `maxIter`; so a cold
  start whose error falls only slowly, as for a plan close to a permutation at
  small ε, still converges. With `epsilonScaling: 0` there is no schedule to
  return to, and such a run reports `converged: false`.
- `emdVerify` returns `ok: true` only when the certificate holds at `tol`;
  its marginal conditions are relative to the total mass Σa, so `emd`'s own
  plan passes at the default `tol` at every scale of the masses. A defect of
  the result's values (an entry that is not finite or not a number, a cost
  that is not a number, a wrong length, a negative plan entry, a cost that
  does not match the plan) is a violation
  named in `reason`; a problem out of range (weights that are not finite
  and non-negative, masses that differ by more than a relative 1e-9, a
  non-finite `M`, a `tol` that is not finite and non-negative) throws, as
  it does in `emd`.
- `barycenter` succeeds only when both the histogram change and the
  coupling residual meet `tol`; otherwise it returns the last iterate with
  `converged: false`. `maxIter: 0` is an error, and so are histograms of
  different masses.
- `entropicGromovWasserstein` needs symmetric structure matrices. Its status
  reports the stopping and feasibility checks. Convergence does not
  guarantee a local minimum. The plan can depend on `initialPlan`.
- `sinkhornDivergence` reports `converged`, `marginalError` and
  `iterations` for its three solves together; `converged` also needs a
  finite `divergence`. Inspect them before using the value.
- `sinkhornUnbalanced` stops when a sweep at the final ε moves no potential
  by more than `tol · ε`; `converged` also needs a finite `transportCost`, `mass`,
  `f` and `g`, and potentials that resolve ε (`max |f_i| + max |g_j| <
  2⁵² · reg` over the points of positive weight), which fails for
  `reg / max(M)` below about 1e-16 and for a very large `regM` with unequal
  masses. Such a run returns its last iterate with `converged: false`, as
  `sinkhorn` does.
- `sinkhornUnbalanced` with `regM: Infinity` is balanced Sinkhorn and
  needs equal masses. It does not restart a stalled cold start on the
  ε-scaling schedule as `sinkhorn` does; use `sinkhorn` for balanced problems.
- `randomDirections` gives the same bits for a seed wherever it runs (seeds
  that differ by a multiple of 2³² give the same stream): for d ≥ 4 it takes
  fdlibm's logarithm, not `Math.log`, which V8 computes differently on arm64
  than on x86-64.
- Rosetta for Linux (Docker Desktop's linux/amd64 containers on Apple
  silicon) mis-executes two x86-64 patterns that V8 emits for f64x2 lane
  reads. The build reads every lane through an integer lane instead
  (the same bits everywhere).
  x86-64 Node on macOS (macOS's own Rosetta) is not affected.
- Integer controls (`d`, `n`, `count`, `maxIter`, `innerMaxIter`,
  `maxPivots`, `checkEvery`, `levelSweeps`) must be integers from their
  minimum to 2³² − 1 and `seed` a safe integer: a fraction or a value that
  would wrap at the wasm boundary is a `RangeError`, not a truncated value.
  `epsilonScaling` must be 0 or in (0, 1).

### Precision

CPU is f64. WebGPU is f32: scale coordinates to O(1) and keep
`ε / max C ≳ 1e-4`; for smaller ε or a sparse plan use `emd`.

`GpuSinkhorn.solve` rejects with a `RangeError`, before allocating any GPU
buffer, input the f32 kernels cannot represent: a coordinate that is not
finite as f32 (NaN, ±∞, or |v| > 3.4e38, so `1e40` is an error), a squared
point-cloud diameter above 3.4e38 or whose ratio to `reg` is, a `reg` that is
not finite or is below the smallest normal f32 (1.2e-38), and points whose
buffers exceed the device's storage limits; also integer controls that are
not u32 integers (`maxIter`, `checkEvery`, `levelSweeps`) and, for balanced OT
(`regM: Infinity`), masses that differ by more than a relative 1e-9 plus the
f32 rounding of weights given as a `Float32Array` (2⁻²⁴ of that side's
total). Weights that are not numbers and unknown keys of the options or of
the problem are `TypeError`s. Points have at most four coordinates (`x.d` from 1 to 4). The
ε-scaling schedule has at most 1024 levels (as on the CPU); a ratio so close
to 1 that it would need more throws and names the cap. The weights are copied
when `solve` is called, and buffers are released on every exit path,
including failures. For balanced OT, `converged` also requires the plan's
mass to be within `tol` of the total of `a`. With `maxIter: 0`, balanced OT
checks the starting plan once, as `sinkhorn` does; unbalanced OT runs no
sweep and reports `converged: false`, as `sinkhornUnbalanced` does.

## Input size limits

These are measured largest successful calls, not guaranteed limits. A doubling
ladder was run with a fresh process per size, a 60-second call budget after the
input was generated, and a 10,000,000 ceiling for sample and point counts in the
native build (native processes were stopped above 64 GiB resident memory) on the
Apple M2 Ultra described above, with Node v24.4.0, Chrome for Testing,
Playwright WebKit and native Rust. Sizes, costs and weights are stated in each
row; for sliced Wasserstein the size is the number of points on each side, and for
`wasserstein1d` the sample length.

| Workload and parameters | Node 24 | Chrome | WebKit | Native Rust |
|---|---:|---:|---:|---:|
| emd, n by n, weights 1/n, cost = squared Euclidean between two independent uniform clouds in the unit square [0,1]^2, maxPivots omitted (the default) | 8192 | 8192 | 8192 | 32768 |
| sinkhorn, same n by n cost and uniform weights as emd, reg 0.1, tol 1e-6, maxIter 10000 (the default), epsilonScaling 0.5 (the default), method sinkhornStabilized (the default), overrelaxation true (the default) | 8192 | 8192 | 8192 | 32768 |
| slicedWasserstein, two uniform clouds in the unit square [0,1]^2, p 2, four axis directions (1,0), (-1,0), (0,1), (0,-1). Size is the number of points on each side | 33554432 | 33554432 | 33554432 | 10000000 |
| wasserstein1d, two independent uniform samples in [0,1], p 1, weights omitted (uniform). The return value is W_1^1. Size is the sample length | 67108864 | 67108864 | 67108864 | 10000000 |

The next size tested in each runtime, and what stopped it:

| Workload | Node next size / stop | Chrome next size / stop | WebKit next size / stop | Native next size / stop |
|---|---|---|---|---|
| EMD | 16384 `TOO_LARGE` | 16384 `TOO_LARGE` | 16384 `TOO_LARGE` | 65536 timeout at 60000 ms |
| Sinkhorn | 16384 `TOO_LARGE` | 16384 `TOO_LARGE` | 16384 `TOO_LARGE` | 65,536 points per side. The run stopped at the 64 GiB resident-memory limit. |
| Sliced Wasserstein | 67108864 `TOO_LARGE` | 67108864 `TOO_LARGE` | 67108864 `TOO_LARGE` | ceiling 10000000; returned ok |
| Wasserstein 1D | 134217728 `TOO_LARGE` | 134217728 `TOO_LARGE` | 134217728 `TOO_LARGE` | ceiling 10000000; returned ok |

At the next WebAssembly size the allocation fails, the instance is replaced and
`TOO_LARGE` is thrown (see Errors); the next small call works without `load()`.
Native sliced and one-dimensional sizes reached the measurement ceiling and
returned ok. Native infallible allocation failure follows the operating system
and can abort the process; the native crates make no package-wide recovery
promise.

Large up-front vector reservations, repeated buffers, resizes and known-length
collections check their byte count before Rust builds a wasm32 layout, using
wide arithmetic. A refusal records the requested bytes, alignment, phase and
committed pages without allocating, and takes the same recovery path
(`details.capacityOverflow: true`). A buffer that grows past the ceiling where
its growth is not checked is refused by Rust's standard library before any
allocation, without its size. A panic hook in the module records it, and it is
reported the same way, with `details.capacityOverflow: true`, `alignment` 0 and
`requestedBytes` 2,147,483,648, the smallest size refused; the message says
`at least 2.00 GiB requested`. The checked ceiling describes one buffer, not
the whole working set, and it does not promise survival of host heap exhaustion
or an operating-system kill.

## Security

Please report vulnerabilities privately, by email to security@topolab.ai.

## Licence

MIT ([LICENSE](LICENSE)); third-party notices in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

### Diagram matching inputs

First persistence diagram D and second persistence diagram E. Rust names these arguments `dgm1` and `dgm2`, respectively.

For Sinkhorn, unbalanced Sinkhorn and GPU Sinkhorn, `transportCost` has the same meaning as Rust and Python `transport_cost`. Transport cost ⟨P,C⟩, excluding entropy and marginal penalties.

A matched pair identifies entries in a diagram matching. Rust exposes `distances::MatchedPair` and `distances::DistanceError` in TDA and `persistence::Pair` and `OtError` in OT. See [34](https://topolab.ai/ot/docs/references/#kerber-morozov-and-nigmetov-2017), §2.

For EMD verification, `result`, `EmdPlan` and Rust `Claim` denote the same input. Proposed EMD solution to verify, comprising the dense transport plan, reported transport cost and the two dual potentials.
