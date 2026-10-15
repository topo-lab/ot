# Migrating from ot-wasm 0.1 to @topolab/ot-wasm 0.2

Version 0.2.0 renames the package and changes the API in one step, with no
aliases: every 0.1 name below is gone. The decisions behind it are the API
review of 2026-10 (rows s1–s5, g1–g14, u1–u4, o1–o9, p1–p5).

Four changes return a different value without throwing, so check them
first:

- `pairwiseCost` with `metric: "minkowski"` returns the Minkowski distance
  `|x − y|_p = (Σ_k |x_k − y_k|^p)^(1/p)`, as SciPy's `cdist` and POT's
  `ot.dist` do; 0.1 returned its p-th power under that name. For the `W_p`
  ground cost (the 0.1 value), raise the entries to `p`.
- `wasserstein1d` uses `p = 1` when `p` is omitted (it was 2). Pass `p: 2`
  to keep the old result.
- `emdVerify` returns `{ ok, reason }` (it returned `""` for a valid
  certificate). `if (emdVerify(…))` was true when the check failed; an
  object is always truthy, so test `.ok`.
- `sinkhorn`'s `converged` is true exactly when the reported
  `marginalError` is finite and at most `tol`; in 0.1 it said whether the
  in-loop stopping rule fired, which could be true with `marginalError`
  above `tol` or `NaN`. A failed check continues within `maxIter`, so at
  `tol: 0` or near the rounding level of the residual a run can now use the
  whole budget and return `converged: false`. `sinkhornDivergence` follows
  its three solves, and its `marginalError` is `NaN` when one of theirs is.

`gromovWasserstein` takes the two structure matrices first, then the two
weight vectors (POT's order): a call in the 0.1 order fails the length
check (`C1: expected length …`) unless n = m².

## Table

| 0.1 | 0.2 |
|---|---|
| **Package and loading** | |
| `import … from "ot-wasm"` | `import … from "@topolab/ot-wasm"` |
| `import { GpuSinkhorn } from "ot-wasm/gpu"` | `import { GpuSinkhorn } from "@topolab/ot-wasm"` |
| `import { GpuMatmul, GpuMatrix } from "ot-wasm/experimental"` | `import { GpuMatmul, GpuMatrix } from "@topolab/ot-wasm/experimental"` |
| `ot-wasm/pkg/ot_wasm_bg.wasm` (copied or imported by path) | `@topolab/ot-wasm/ot.wasm` |
| `ot-wasm/pkg/ot_wasm.js` and its exports (`sinkhorn_solve`, `emd_run`, …) | not exported; use the functions below |
| `await initOt()` | `await load()` |
| `await initOt(url)`, `initOt(bytes)`, `initOt(module)`, `initOt({ module_or_path })` | `await load(url)`, `load(bytes)`, `load(module)` |
| (none) | `unload()`, `isLoaded()` |
| `version()` (worked before `initOt`) | `version()` after `load()`; it throws before |
| `randomDirections(…)`, `emdVerify(…)` (TypeScript; worked before `initOt`) | after `load()` (Rust since 2026-10-15); they throw before |
| **Point clouds and costs** | |
| flat `x` with a separate `d` | `{ coords: Float64Array, d }`; `pointCloud(rows)` converts nested arrays |
| `pairwiseCost(x, y, d)` | `pairwiseCost({ coords: x, d }, { coords: y, d })` |
| `pairwiseCost(x, y, d, metric, p)` | `pairwiseCost({ coords: x, d }, { coords: y, d }, { metric, p })` |
| `pairwiseCost(x, y, d, "minkowski", p)`: `\|x − y\|_p^p`, the p-th power of the Minkowski distance | `pairwiseCost(…, { metric: "minkowski", p })`: the Minkowski distance `\|x − y\|_p` itself (SciPy's `cdist`, POT's `ot.dist`); the 0.1 value is `.map((v) => v ** p)` of it |
| **Entropic OT** | |
| `sinkhorn(a, b, cost, opts).transportCost` | `sinkhorn(a, b, M, opts).cost` |
| `opts.epsilonScaling` negative, NaN or ≥ 1 (no scaling, or an error for ≥ 1) | `RangeError`; pass `0` for no scaling |
| `sinkhornPlan(a, b, cost, f, g, reg)` | `sinkhornPlan(a, b, M, f, g, reg)` (same positions) |
| `sinkhornDivergence(a, b, cXY, cXX, cYY, opts)` | `sinkhornDivergence(a, b, MXY, MXX, MYY, opts)` (same positions) |
| `.otXY`, `.otXX`, `.otYY` of the divergence | `.costXY`, `.costXX`, `.costYY` |
| `method`, `overrelaxation` in the divergence's options (ignored) | not in `EntropicOptions` (still ignored at run time) |
| `sinkhornUnbalanced(a, b, cost, opts).transportCost` | `sinkhornUnbalanced(a, b, M, opts).cost` |
| `method`, `overrelaxation` in the unbalanced options (ignored) | not in `UnbalancedOptions` (still ignored at run time) |
| **Exact OT** | |
| `emd(a, b, cost)` | `emd(a, b, M)` |
| `emd(a, b, cost, maxPivots)` | `emd(a, b, M, { maxPivots })` |
| `EmdResult`, a class whose `support`, `mass`, `u`, `v`, `plan` were getters (a spread or `postMessage` kept only `cost` and `pivots`) | a plain object: a spread, `structuredClone` and `postMessage` keep every field |
| `emdVerify(a, b, cost, r) === ""` | `emdVerify(a, b, M, r).ok` |
| `emdVerify(a, b, cost, r)` (the violated condition) | `emdVerify(a, b, M, r).reason` |
| `emdVerify(a, b, cost, r, tol)` | `emdVerify(a, b, M, r, { tol })` |
| `emdVerify` with invalid weights, unequal masses or a bad `tol`: a violation string | `RangeError` naming the argument |
| `emdVerify` on a result without `plan`, `u` or `v`: a violation string | `TypeError` |
| **One-dimensional and sliced** | |
| `wasserstein1d(x, y, a, b)` (p = 2) | `wasserstein1d(x, y, { a, b, p: 2 })` |
| `wasserstein1d(x, y, a, b, p)` | `wasserstein1d(x, y, { a, b, p })`; omitted `a`, `b` are uniform |
| `slicedWasserstein(x, y, d, a, b, projections)` | `slicedWasserstein({ coords: x, d }, { coords: y, d }, { a, b, projections })` |
| `slicedWasserstein(x, y, d, a, b, projections, p)` | `slicedWasserstein({ coords: x, d }, { coords: y, d }, { a, b, projections, p })` |
| `randomDirections(l, d)` | `randomDirections(count, d)` |
| `randomDirections(l, d, seed)` | `randomDirections(count, d, { seed })` |
| **Barycenters and Gromov–Wasserstein** | |
| `barycenter(hists, n, cost, weights, opts)` | `barycenter(hists, n, M, weights, opts)` (same positions) |
| `gromovWasserstein(d1, p, d2, q, opts)` | `gromovWasserstein(C1, C2, a, b, opts)` (`C1 = d1`, `C2 = d2`, `a = p`, `b = q`) |
| `.gwDist` of the Gromov–Wasserstein result | `.cost` |
| **Persistence diagrams** | |
| `diagramWasserstein(dgm1, dgm2)` (order 1) | `diagramWasserstein(D, E, { order: 1 })`: `order` is required |
| `diagramWasserstein(dgm1, dgm2, { order, internalP })` | `diagramWasserstein(D, E, { order, internalP })` |
| `diagramBottleneck(dgm1, dgm2)` | `diagramBottleneck(D, E)` |
| **WebGPU** | |
| `solver.solve({ x, y, d, a, b }, opts)` | `solver.solve({ x: { coords: x, d }, y: { coords: y, d }, a, b }, opts)` |
| `solve` option `reach` | `regM` (the same ρ as `sinkhornUnbalanced`'s `regM`, POT's `reg_m`) |
| `.transportCost` of the GPU result | `.cost` |
| `GpuMatmul.release()` (the instance stayed usable) | `GpuMatmul.dispose()` or `using`; later calls throw, and a device that `create` made is destroyed |
| `GpuMatrix.destroy()` | `GpuMatrix.dispose()` or `using` |
| **Errors** | |
| every failure an `Error` | `TypeError` (wrong type), `RangeError` (out of range), `Error` (inside the engine, or before `load`) |
| `invalid parameter maxIter (max_iter)=1.5` | `maxIter must be an integer from 0 to 4294967295, got 1.5` |
| engine names in messages: `cost`, `reg_m`, `max_iter`, `epsilon_scaling`, `dgm1`, `dgm2`, `internal_p`, `p`/`q` (GW weights), `initial_plan` | the API's: `M`, `regM`, `maxIter`, `epsilonScaling`, `D`, `E`, `internalP`, `a`/`b`, `initialPlan` |
| **Types** | |
| `SinkhornResult.transportCost`, `UnbalancedResult.transportCost`, `GpuSinkhornResult.transportCost` | `.cost` |
| `SinkhornDivergenceResult.otXY`, `.otXX`, `.otYY` | `.costXY`, `.costXX`, `.costYY` |
| `GromovResult.gwDist` | `GromovResult.cost` |
| `SinkhornResult.converged`: the in-loop stopping rule fired | true exactly when the reported `marginalError` is finite and at most `tol` |
| `GpuSinkhornProblem.d` | `x.d` and `y.d` |
| `GpuSinkhornOptions.reach` | `GpuSinkhornOptions.regM` |
| options typed inline (`SinkhornOptions & { regM }`, `{ reg; maxIter?; … }`) | `UnbalancedOptions`, `EntropicOptions`, `EmdOptions`, `EmdVerifyOptions`, `Wasserstein1dOptions`, `SlicedWassersteinOptions`, `RandomDirectionsOptions`, `BarycenterOptions`, `GromovOptions`, `DiagramWassersteinOptions`, `PairwiseCostOptions` |

## Apps

Apps that copied `pkg/ot_wasm_bg.wasm` into their public folder copy
`node_modules/@topolab/ot-wasm/pkg/ot_wasm_bg.wasm` resolved through the
`./ot.wasm` export instead (in Node: `import.meta.resolve("@topolab/ot-wasm/ot.wasm")`),
or let the bundler resolve `load()`'s default `new URL("ot_wasm_bg.wasm",
import.meta.url)`. Workers that read `emd` results field by field can post
the result whole.
