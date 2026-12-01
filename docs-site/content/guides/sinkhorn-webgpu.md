---
title: Sinkhorn on WebGPU
description: GpuSinkhorn, log-domain Sinkhorn in f32 between point clouds of at most four coordinates, with the cost computed on the fly.
---

`GpuSinkhorn` solves entropic optimal transport between two point clouds on WebGPU, in f32, for the squared Euclidean cost. The cost is computed on the fly and never stored, so memory is O(n + m) instead of O(n·m). It is balanced by default and unbalanced with a finite `regM`.

`GpuSinkhorn` is in the npm package only: the Python package and the Rust crate have the f64 CPU solvers of [Entropic OT on the CPU](/guides/sinkhorn-cpu/) and [Unbalanced OT](/guides/unbalanced/).

```js
import { GpuSinkhorn, pointCloud } from "@topolab/ot";

const x = pointCloud([
  [0, 0],
  [1, 0],
  [0, 1],
]);
const y = pointCloud([
  [1, 1],
  [2, 0],
  [0, 2],
]);
const a = [1 / 3, 1 / 3, 1 / 3];
const b = [1 / 3, 1 / 3, 1 / 3];

// GpuSinkhorn.available is true when navigator.gpu exists (no adapter guarantee)
const gpu = await GpuSinkhorn.create(); // or create(device) to reuse a GPUDevice
const r = await gpu.solve(
  { x, y, a, b }, // d = x.d = y.d, from 1 to 4
  { reg: 0.05, tol: 1e-4 },
);
// { f, g, cost, mass, marginalError, iterations, converged, timeMs }
console.log(r.converged, r.cost.toFixed(4));
```

`GpuSinkhorn` does not need `load()`. It keeps no buffer between solves, so it has no `dispose`; every buffer a solve creates is destroyed on every exit path, including failures.

## The kernel

Each half-step is a log-sum-exp reduction over the other side's points, with 64 threads per output row and a workgroup-memory reduction (no subgroups needed), following the online log-sum-exp pattern of KeOps [@charlier-et-al-2021] and tiled log-domain Sinkhorn on GPUs [@ye-et-al-2026]. ε levels above the target run `levelSweeps` sweeps each as warm starts; the target level is checked every `checkEvery` sweeps, each check being one GPU readback. A final dispatch computes `⟨P, C⟩` and the mass. No n × m buffer exists at any point.

## Options

| Option           | Meaning                                                                                          | Default    |
| ---------------- | ------------------------------------------------------------------------------------------------ | ---------- |
| `reg`            | Entropic regularisation ε, in units of squared distance; a normal positive f32. Required.        | —          |
| `maxIter`        | Most sweeps at the final ε (an integer ≥ 0).                                                     | 1000       |
| `tol`            | Balanced: stop when ‖P1 − a‖₁ ≤ tol (see `marginalError`). Unbalanced: stop when max\|Δf\|/ε ≤ tol. | 1e-4       |
| `epsilonScaling` | ε-scaling ratio in (0, 1), or 0 for none.                                                        | 0.5        |
| `checkEvery`     | Check convergence every k sweeps (an integer ≥ 1).                                               | 10         |
| `levelSweeps`    | Sweeps per ε level above the target (an integer ≥ 1).                                            | 5          |
| `regM`           | KL penalty ρ > 0 on each marginal, as `regM` of `sinkhornUnbalanced`; `Infinity` is balanced OT. | `Infinity` |
| `omega`          | Over-relaxation ω in [1, 2).                                                                     | 1          |

With a finite `regM` each update is damped by ρ / (ρ + ε), the unbalanced scaling [@chizat-et-al-2018].

## The result

| Field           | Meaning                                                                                       |
| --------------- | --------------------------------------------------------------------------------------------- |
| `f`, `g`        | Dual potentials, `Float32Array`.                                                              |
| `cost`          | Transport cost `⟨P, C⟩` of the plan for the squared Euclidean cost, without the entropy term. |
| `mass`          | Total mass of the plan.                                                                       |
| `marginalError` | The residual of the last check; `Infinity` if no check ran. Balanced: ‖P1 − a‖₁ of the plan of the returned `g` and of `f` before its last row update (that plan's columns are `b`); the returned `f` is that update, so the plan of the returned potentials has rows `a` and columns within `marginalError` of `b`. Unbalanced: max\|Δf\|/ε of that last update. |
| `iterations`    | Sweeps over all ε levels.                                                                     |
| `converged`     | Whether the residual met `tol` within `maxIter` and, for balanced OT, `mass` is within `tol` of the total of `a`. With `maxIter: 0`, balanced OT checks the starting plan once, as `sinkhorn` does; unbalanced OT runs no sweep and reports `false`, as `sinkhornUnbalanced` does. |
| `timeMs`        | Wall time in milliseconds, readbacks included.                                                |

## Precision and input limits

WGSL has no f64, so the kernel runs in f32 and the potentials come back as `Float32Array`. Scale coordinates to O(1) and keep `ε / max C ≳ 1e-4`; for a smaller ε or a sparse plan use [`emd`](/guides/exact-ot/) or [CPU `sinkhorn`](/guides/sinkhorn-cpu/).

WGSL has no −∞: the kernel uses −1e30 for the log of a zero weight and clamps every `exp` argument, so a raw potential near a zero-weight point can read about −1e30.

`solve` rejects with a `RangeError`, before it allocates any GPU buffer:

- a coordinate that is not finite as f32 (NaN, ±∞, or \|v\| above 3.4e38, so `1e40` is an error);
- a squared point-cloud diameter above 3.4e38, or one whose ratio to `reg` is (the kernels divide every cost by ε);
- a `reg` that is not finite or is below the smallest normal f32 (1.2e-38);
- integer controls (`maxIter`, `checkEvery`, `levelSweeps`) that are not u32 integers, a negative or non-finite `tol`, an `epsilonScaling` outside 0 or (0, 1), a `regM` that is not positive, an `omega` outside [1, 2);
- for balanced OT (`regM: Infinity`), masses that differ by more than a relative 1e-9 plus the f32 rounding of weights given as a `Float32Array` (2⁻²⁴ of that side's total), so uniform `Float32Array` weights of different lengths are balanced;
- weights that are not a `Float32Array`, a `Float64Array` or an array of numbers, and an unknown key of the options, of the problem `{ x, y, a, b }` or of a point cloud `{ coords, d }` (`TypeError`s);
- points whose buffers exceed the device's storage limits;
- points with more than four coordinates (`x.d` must be 1 to 4);
- an ε-scaling schedule that would need more than 1024 levels.

The weights are copied when `solve` is called, so changing the caller's arrays while the solve runs has no effect on it. `GpuSinkhorn.create()` rejects when there is no WebGPU adapter, and with a `TypeError` when `device` is not a `GPUDevice`.

Outside the documented range (for example coordinates around 1e19 with `reg: 1`), the f32 kernels can lose the plan's mass; for balanced OT such a solve reports `converged: false`.

## Accuracy

On the parity scenarios run in headless Chrome with WebGPU on Metal, the GPU kernel's transport costs were within 1e-5 relative of the f64 CPU solver (largest measured 7.8e-6, on the 0.2.0 build); the parity gate allows 2e-3. This is a tested gate on named scenarios, not a universal f32 accuracy bound. The scenarios are listed under [Performance](/concepts/performance/#webgpu-parity).

The WebGPU solver has no reviewed speed measurement, so these docs give no speed for it.
