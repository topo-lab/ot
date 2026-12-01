---
title: Unbalanced OT
description: sinkhornUnbalanced, entropic transport with KL penalties on the marginals instead of fixed marginals.
---

`sinkhornUnbalanced(a, b, M, { reg, regM, maxIter, tol, epsilonScaling })` solves entropic transport in which the plan's marginals are penalised instead of fixed, so `a` and `b` may carry different total mass:

`min_P ⟨P, M⟩ + ε KL(P | a ⊗ b) + ρ KL(P1 | a) + ρ KL(Pᵀ1 | b)`

with `ε = reg` and `ρ = regM` (POT's `reg_m`). `regM` sets how expensive it is to create or destroy mass rather than move it. The solver is the unbalanced scaling algorithm [@chizat-et-al-2018]: the balanced log-domain update damped by ρ / (ρ + ε), on the same stabilised kernel as `sinkhorn`, over-relaxed.

```js
import { load, pointCloud, pairwiseCost, sinkhornUnbalanced, sinkhornPlan } from "@topolab/ot";

await load();

const x = pointCloud([[0], [1]]);
const y = pointCloud([[0.2], [1.2]]);
const a = [0.6, 0.4]; // total mass 1.0
const b = [0.5, 0.3]; // total mass 0.8
const M = pairwiseCost(x, y);

const r = sinkhornUnbalanced(a, b, M, { reg: 0.05, regM: 1.0 });
// { f, g, cost, mass, iterations, converged }
console.log(r.converged, r.cost.toFixed(4), r.mass.toFixed(4)); // true, '0.0344', '0.8604'

// the dense plan, from the same potentials
const P = sinkhornPlan(a, b, M, r.f, r.g, 0.05);
console.log(P.length); // 4
```

```python title="Python"
import numpy as np
import topolab_ot as ot

x = np.array([[0.0], [1.0]])
y = np.array([[0.2], [1.2]])
a = np.array([0.6, 0.4])  # total mass 1.0
b = np.array([0.5, 0.3])  # total mass 0.8
M = ot.pairwise_cost(x, y)

r = ot.sinkhorn_unbalanced(a, b, M, reg=0.05, reg_m=1.0)
# UnbalancedResult(f, g, cost, mass, iterations, converged)
print(r.converged, f"{r.cost:.4f}", f"{r.mass:.4f}")  # True 0.0344 0.8604

# the dense plan, from the same potentials
P = ot.sinkhorn_plan(a, b, M, r.f, r.g, 0.05)
print(P.shape)  # (2, 2)
```

## Options

| Option           | Meaning                                                                                                | Default |
| ---------------- | ------------------------------------------------------------------------------------------------------ | ------- |
| `reg`            | Entropic regularisation ε > 0, in cost units. Required.                                                | —       |
| `regM`           | KL penalty ρ > 0 on each marginal; `Infinity` is balanced OT and needs equal masses. Required.         | —       |
| `maxIter`        | Most sweeps at the final ε (an integer ≥ 0).                                                           | 10000   |
| `tol`            | Stop when max\|Δf\|/ε and max\|Δg\|/ε over one sweep at the final ε are at most `tol`; finite and ≥ 0. | 1e-10   |
| `epsilonScaling` | ε-scaling ratio in (0, 1), or 0 for none.                                                              | 0.5     |

## The result

| Field        | Meaning                                                                                                                                         |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `f`, `g`     | Dual potentials on the sources and targets.                                                                                                     |
| `cost`       | Transport cost `⟨P, M⟩` of the plan, without the entropy or penalty terms.                                                                      |
| `mass`       | Total mass of the plan; it need not equal the total of `a` or `b`.                                                                              |
| `iterations` | Sweeps over all ε levels.                                                                                                                       |
| `converged`  | Whether a sweep at the final ε met `tol` within `maxIter`, with a finite `cost`, `mass`, `f` and `g` and potentials that resolve ε (see below). |

## Behaviour

- As ρ → ∞ the problem becomes balanced Sinkhorn; as ρ → 0 the potentials go to zero and the plan to `P_ij = a_i b_j exp(−M_ij / ε)`.
- `tol` bounds the change of the potentials, not a marginal error: the marginals are not prescribed. There is no `marginalError` field.
- `converged` is `false` when `cost`, `mass` or a potential (that of a zero-weight point included) is not finite, and when the potentials no longer resolve ε: `max |f_i| + max |g_j| ≥ 2⁵² · reg` over the points of positive weight. Their rounding alone is then of the order of `reg`, so the plan `a_i b_j exp((f_i + g_j − M_ij) / reg)` is not determined, and a sweep can stop moving the potentials far from the solution. This happens for `reg / max(M)` below about 1e-16, and for a very large `regM` (1e100) with unequal masses. The run returns its last iterate, as `sinkhorn` does at such scales; raise `reg` or lower `regM`.
- `regM: Infinity` is balanced Sinkhorn and needs equal masses. It does not restart a stalled cold start on the ε-scaling schedule as `sinkhorn` does; use [`sinkhorn`](/guides/sinkhorn-cpu/) for balanced problems.
- `method` and `overrelaxation` are not options of `sinkhornUnbalanced`.
- On WebGPU, [`GpuSinkhorn`](/guides/sinkhorn-webgpu/) with a finite `regM` solves the same problem for point clouds in f32.

## Accuracy

On the package's committed fixtures, results agree with POT `sinkhorn_unbalanced` to less than 1e-7 in absolute value. This is a finite-corpus comparison, not a uniform error bound.
