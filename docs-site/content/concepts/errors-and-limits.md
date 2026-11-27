---
title: Errors and input limits
description: The error types every function throws, the TOO_LARGE memory error and its recovery, and the measured largest inputs.
---

## Error types

Every public function checks its arguments before it computes anything.

| Error                                 | When                                                                                                                                                                    | Example message                                                                                                                                                                 |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TypeError`                           | A value of the wrong type, an entry of a number array that is not a number, or an unknown key of an options or input object                                             | `x must be a point cloud { coords: Float64Array, d: number }, got an object`, `a[1] must be a number, got null`, `sinkhorn: unknown option "maxiter" (did you mean "maxIter"?)` |
| `RangeError`                          | A value out of range                                                                                                                                                    | `regM must be positive (Infinity for balanced OT), got 0`, `M: expected length 4, got 3`, `maxIter must be an integer from 0 to 4294967295, got 1.5`                            |
| `RangeError` with `code: "TOO_LARGE"` | An input too large for the module's memory                                                                                                                              | see below                                                                                                                                                                       |
| `Error`                               | A failure inside the engine (the exact solver's pivot guard, a missing WebGPU adapter, a shader that does not compile), or a call that needs the module before `load()` | `@topolab/ot is not loaded: await load() first`                                                                                                                                 |

The message names the parameter as the API calls it and, for a value out of range, the values it may take. Numbers in a message are spelled as JavaScript spells them (`String(x)`: `Infinity`, `1e-7`). Test the type and the code, not the message.

```js
import { load, sinkhorn } from "@topolab/ot";

await load();

const a = [1];
const b = [1];
const M = [0]; // 1 × 1
try {
  sinkhorn(a, b, M, { reg: -1 });
} catch (error) {
  console.log(error instanceof RangeError, error.message); // true, 'reg must be positive and finite, got -1'
}
```

Typical causes: a misspelled option key; a string or `null` in a weight, coordinate or cost array; mismatched lengths of weights, points and cost matrix; a non-finite or negative weight; unequal total mass on a balanced solver; ε ≤ 0; a fractional integer control such as `maxIter: 1.5`; a GPU dimension outside 1 to 4; no WebGPU adapter (`GpuSinkhorn.create()` rejects).

### Options and arrays

An options object may hold only the keys its function documents: another key, such as `maxiter` for `maxIter` or `regM` passed to `sinkhorn`, is a `TypeError` that names the function and the key, and says which known key it differs from only in case. A known key set to `undefined` reads as absent. Input objects are checked the same way: a point cloud may hold only `coords` and `d`, the problem of `GpuSinkhorn.solve` only `x`, `y`, `a` and `b`, and the result `emdVerify` checks only the keys of an `emd` result (`GpuSinkhorn.solve: unknown key "c" in problem`).

Every entry of a number array (weights, coordinates, costs, diagrams) must be a number: a string, `null`, a boolean or a hole is a `TypeError` that names the parameter and the index. A `Float64Array` is used as it is. Typed arrays made in another realm (a Node `vm` context, an iframe, a test runner's sandbox) are accepted like this realm's.

### Integer controls

`d`, `n`, `count`, `maxIter`, `innerMaxIter`, `maxPivots`, `checkEvery` and `levelSweeps` must be integers from their minimum to 2³² − 1, and `seed` a safe integer. A fraction or a value that would wrap at the wasm boundary is a `RangeError`, not a truncated value. `epsilonScaling` must be 0 or in (0, 1).

## `TOO_LARGE`: input too large for WebAssembly memory

The module's memory is limited: 4 GiB in this build, and no single allocation above 2,147,483,647 bytes. A call whose buffers do not fit does not crash the page. It throws a `RangeError` with `error.code === "TOO_LARGE"` and an `error.details` object (the types are `CapacityError` and `CapacityDetails`).

```js
import * as ot from "@topolab/ot";

await ot.load();

const n = 100_000; // a 100,000 × 100,000 cost matrix is 74.5 GiB
const cloud = { coords: new Float64Array(2 * n), d: 2 };
try {
  ot.pairwiseCost(cloud, cloud);
} catch (error) {
  if (error.code !== "TOO_LARGE") throw error;
  console.log(error instanceof RangeError, error.details.function, error.details.phase); // true, 'pairwiseCost', 'cost matrix'
  console.log(typeof error.details.estimatedMaxInput, error.details.estimateUnit); // 'number', 'points per side'
}

// The next call works as it is: no load() is needed.
console.log(ot.pairwiseCost(ot.pointCloud([[0, 0]]), ot.pointCloud([[3, 4]]))[0]); // 25
```

### Fields of `error.details`

| Field                                                                        | Meaning                                                                                                                                                                                           |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `function`, `phase`                                                          | The call, and the structure being built when memory ran out (`cost matrix`, `transport plan`, `matrix product`, `input-copy`, `output-copy`, or `allocator` when the exact structure is unknown). |
| `input`, `parameters`                                                        | The sizes and options of the failing call.                                                                                                                                                        |
| `requestedBytes`                                                             | The buffer capacity that was requested (the total, on a resize); 2,147,483,648, a lower bound, when the message says `at least`.                                                                  |
| `memoryBytes`, `committedBytes`                                              | Linear memory committed at the failure, including free allocator space. Live usage is unknown.                                                                                                    |
| `limitBytes`, `allocationLimitBytes`                                         | The module's maximum memory, and the largest single allocation (2,147,483,647 bytes).                                                                                                             |
| `estimatedMaxInput`, `estimateUnit`, `estimatedInputShape`, `estimateMethod` | Where a growth model exists: a rounded-down size to retry with in a fresh instance, its unit, the matrix shape and how it was derived. An estimate, not a guarantee.                              |
| `capacityEstimate`                                                           | A ceiling for one buffer (`maximumElements`), and for `pairwiseCost` the largest equal sample count that fits. Not a whole-input estimate.                                                        |
| `capacityReference`                                                          | When present, the largest size a benchmark run completed at the stated uniform-data parameters. Not a universal limit.                                                                            |
| `capacityOverflow`, `alignment`, `elements`, `elementBytes`                  | Set when the request was refused before the allocator was asked: by a checked size computation, or by Rust's standard library for a buffer whose growth is not checked (`alignment` 0).           |

`functionId`, `phaseId`, `recoveryMilliseconds` and `inUseBytes` (always `null`) are diagnostics for bug reports and are not part of the stable API.

Large up-front reservations, repeated buffers, resizes and known-length collections check their byte count before the allocation is attempted. A buffer that grows past the single-allocation ceiling where its growth is not checked is refused by Rust's standard library before any allocation, without its size. A panic hook in the module records it, and it is reported the same way, with `details.capacityOverflow: true`, `alignment` 0 and `requestedBytes` 2,147,483,648, the smallest size refused; the message says `at least 2.00 GiB requested`.

### Recovery

The package replaces the failed WebAssembly instance from its already compiled module before it throws, so the next call works without `load()`, and results returned earlier stay valid. Free large inputs before retrying, retry with fewer points or smaller matrices (start from `estimatedMaxInput`), or use a different tool for that size. A trap with no allocation record (not a memory refusal) is an ordinary `Error` that names the call and carries the original `WebAssembly.RuntimeError` as its `cause`, again after recovery.

`TOO_LARGE` cannot cover the operating system killing the process or tab, a JavaScript engine ending the page on host heap exhaustion, failing to allocate the replacement instance itself (then an `Error` says that recovery failed), or GPU device memory: a `GpuSinkhorn` or `GpuMatmul` buffer above the device's limit is a `RangeError` without a code. The record is for single-threaded builds with unshared memory.

### Two limits that are not `TOO_LARGE`

- `diagramWasserstein` between two diagrams with `(n + 1)(m + 1)` cost entries above 16,777,216 (128 MiB of f64 costs, about 4,096 finite points per side) throws a `RangeError` without a code, before the matrix is allocated: `diagramWasserstein needs 25010001 cost entries, above the limit of 16777216 (about 4096 finite points per side); use fewer points or diagramBottleneck`. It also throws a `RangeError` when a distance to the power `order` overflows, or the sum of powers underflows while the diagrams differ (see [Persistence-diagram distances](/guides/persistence-diagrams/#diagramwasserstein)).
- `GpuSinkhorn.solve` rejects with a `RangeError`, before it allocates a GPU buffer, input that f32 cannot represent (see [Sinkhorn on WebGPU](/guides/sinkhorn-webgpu/#precision-and-input-limits)).

## Memory estimates

`estimatedMaxInput` inverts a working-set model of the failing call with half of the remaining module memory as the budget, and caps it by a matching benchmark reference where one exists.

| Function                                             | Working set in bytes                      |
| ---------------------------------------------------- | ----------------------------------------- |
| `pairwiseCost`                                       | 8nm + 8(dn + 2dm + m)                     |
| `emd`, `emdVerify`, `sinkhorn`, `sinkhornUnbalanced` | 64nm + 512(n + m)                         |
| `sinkhornPlan`                                       | 24nm + 512(n + m)                         |
| `sinkhornDivergence`                                 | 32(nm + n² + m²) + 512(n + m)             |
| `barycenter`                                         | 64n² + 64nk, k histograms                 |
| `gromovWasserstein`                                  | 128(n² + m² + nm) + 512(n + m)            |
| `wasserstein1d`                                      | 72(n + m)                                 |
| `slicedWasserstein`                                  | (80 + 8d)(n + m) + 8 × projection entries |
| `randomDirections`                                   | 16·d·rows + 64·d                          |
| `GpuMatmul`, wasm path                               | 4(nm + k(n + m))                          |
| `diagramWasserstein`                                 | 64(n + 1)(m + 1) + 512(n + m)             |

`diagramBottleneck` has no estimate: its working memory depends on the matching structure, not just the sizes. `GpuSinkhorn` and the GPU buffers of `GpuMatmul` live in device memory, outside this contract.

## Measured input sizes

The largest successful calls of a doubling ladder, run with a fresh process per size, a 60-second call budget after the input was generated, and a 10,000,000 ceiling for sample and point counts in the native build (native processes were stopped above 64 GiB resident memory). Machine: one Apple M2 Ultra, with Node v24.4.0, Chrome for Testing, Playwright WebKit and native Rust. These are measured largest successful calls, not guaranteed limits.

| Workload and parameters                                                                                                  | Node 24  | Chrome   | WebKit   | Native Rust |
| ------------------------------------------------------------------------------------------------------------------------ | -------- | -------- | -------- | ----------- |
| `emd`, n × n, weights 1/n, squared Euclidean cost between two independent uniform clouds in [0, 1]², default `maxPivots` | 8192     | 8192     | 8192     | 32768       |
| `sinkhorn`, the same cost and weights, reg 0.1, tol 1e-6, other options default                                          | 8192     | 8192     | 8192     | 32768       |
| `slicedWasserstein`, two uniform clouds in [0, 1]², p 2, four axis directions; points per side                           | 33554432 | 33554432 | 33554432 | 10000000    |
| `wasserstein1d`, two independent uniform samples in [0, 1], p 1, uniform weights; sample length                          | 67108864 | 67108864 | 67108864 | 10000000    |

The next size tested, and what stopped it:

| Workload            | Node                  | Chrome                | WebKit                | Native                                            |
| ------------------- | --------------------- | --------------------- | --------------------- | ------------------------------------------------- |
| `emd`               | 16384 `TOO_LARGE`     | 16384 `TOO_LARGE`     | 16384 `TOO_LARGE`     | 65536, timeout at 60,000 ms                       |
| `sinkhorn`          | 16384 `TOO_LARGE`     | 16384 `TOO_LARGE`     | 16384 `TOO_LARGE`     | 65536, killed at the 64 GiB resident-memory guard |
| `slicedWasserstein` | 67108864 `TOO_LARGE`  | 67108864 `TOO_LARGE`  | 67108864 `TOO_LARGE`  | ceiling 10000000; returned ok                     |
| `wasserstein1d`     | 134217728 `TOO_LARGE` | 134217728 `TOO_LARGE` | 134217728 `TOO_LARGE` | ceiling 10000000; returned ok                     |

At the next WebAssembly size the allocation fails, the instance is replaced and `TOO_LARGE` is thrown; the next small call works without `load()`. Native allocation failure follows the operating system and can abort the process; the native crates make no package-wide recovery promise.
