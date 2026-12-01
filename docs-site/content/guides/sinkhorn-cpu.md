---
title: Entropic OT — Sinkhorn on CPU
description: sinkhorn, sinkhornPlan and sinkhornDivergence in f64, with their options, stopping rule and convergence behaviour.
---

`sinkhorn(a, b, M, options)` solves entropic optimal transport between the weights `a` (length n) and `b` (length m) for the cost matrix `M` (n × m), in f64. `a` and `b` need equal total mass (relative 1e-9); they need not sum to 1.

```js
import { load, pointCloud, pairwiseCost, sinkhorn, sinkhornPlan } from "@topolab/ot";

await load();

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
const M = pairwiseCost(x, y);

const r = sinkhorn(a, b, M, {
  reg: 0.05, // entropic regularisation ε > 0, in cost units; required
  maxIter: 10000, // most sweeps at the final ε; default 10000
  tol: 1e-9, // L¹ marginal tolerance; default 1e-9
  epsilonScaling: 0.5, // ε-scaling ratio in (0, 1), 0 for none; default 0.5
  method: "log", // "log" (stabilised, default) or "dense" (multiplicative)
  overrelaxation: true, // over-relaxed sweeps at the target ε; default true
});
// { f, g, cost, dualValue, marginalError, iterations, converged }

if (!r.converged) throw new Error(`not converged: marginal error ${r.marginalError}`);
console.log(r.converged, r.cost.toFixed(4)); // true, '1.3333'

// the dense n×m plan P_ij = a_i b_j exp((f_i + g_j − M_ij) / reg)
const P = sinkhornPlan(a, b, M, r.f, r.g, 0.05);
console.log(P.length); // 9
```

```python title="Python"
import numpy as np
import topolab_ot as ot

x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
y = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
a = np.full(3, 1 / 3)
b = np.full(3, 1 / 3)
M = ot.pairwise_cost(x, y)

r = ot.sinkhorn(
    a,
    b,
    M,
    reg=0.05,  # entropic regularisation ε > 0, in cost units; required
    max_iter=10000,  # most sweeps at the final ε; default 10000
    tol=1e-9,  # L¹ marginal tolerance; default 1e-9
    epsilon_scaling=0.5,  # ε-scaling ratio in (0, 1), 0 for none; default 0.5
    method="log",  # "log" (stabilised, default) or "dense" (multiplicative)
    overrelaxation=True,  # over-relaxed sweeps at the target ε; default True
)
# SinkhornResult(f, g, cost, dual_value, marginal_error, iterations, converged)

if not r.converged:
    raise RuntimeError(f"not converged: marginal error {r.marginal_error}")
print(r.converged, f"{r.cost:.4f}")  # True 1.3333

# the dense n × m plan P_ij = a_i b_j exp((f_i + g_j − M_ij) / reg)
P = ot.sinkhorn_plan(a, b, M, r.f, r.g, 0.05)
print(P.shape)  # (3, 3)
```

## The algorithm

- **`method: "log"`** (default) is stabilised kernel scaling with absorption of the scalings into the log potentials [@schmitzer-2019], with safeguarded over-relaxation [@thibault-et-al-2021], a log-domain fallback and ε-scaling for a large cost spread relative to ε.
- **`method: "dense"`** is the multiplicative iteration on the unstabilised kernel [@cuturi-2013], over-relaxed the same way; it falls back to the log domain on underflow.
- **ε-scaling** solves a decreasing sequence of ε levels, each started from the previous one's potentials [@kosowsky-and-yuille-1994; @schmitzer-2019]. The schedule has at most 1024 levels; a ratio so close to 1 that it would need more throws and names the cap.
- **Over-relaxation start.** With over-relaxation on and a cost spread below 1500 ε, `sinkhorn` first runs at the target ε from zero, without the ε-scaling levels. When that stalls (the marginal error does not halve over 50 sweeps), it starts again from zero on the ε-scaling schedule, within the same `maxIter`. With `epsilonScaling: 0` there is no schedule to return to, and such a run reports `converged: false`.

## The result

| Field           | Meaning                                                                                                       |
| --------------- | ------------------------------------------------------------------------------------------------------------- |
| `f`, `g`        | Dual potentials on the sources (length n) and targets (length m).                                             |
| `cost`          | Transport cost `⟨P, M⟩` of the entropic plan, without the entropy term.                                       |
| `dualValue`     | Value of the dual objective.                                                                                  |
| `marginalError` | L¹ error of the plan's marginals at the end.                                                                  |
| `iterations`    | Sweeps over all ε levels.                                                                                     |
| `converged`     | True exactly when the finite reported `marginalError` is at most `tol` and `cost` and `dualValue` are finite. |

`sinkhornPlan(a, b, M, f, g, reg)` needs finite potentials and `M` (a `RangeError` names the first entry that is not), finite, non-negative weights and a positive, finite `reg`, as the solvers do. A plan entry that overflows, from finite potentials too large for this `M` and `reg` (such as `f = [1e300, 0]`), is a `RangeError` too, not `Infinity`.

## When `converged` is true

`converged` certifies a stopping rule on this problem and tolerance, not accuracy in general. A cheap in-loop residual only triggers a full two-marginal check; a failed check continues within the iteration budget. The check uses the plan that `sinkhornPlan` reconstructs from the exported potentials, with row and column sums accumulated sequentially in index order. A feasible initial plan can therefore converge with `maxIter: 0`. With `tol: 0` only an evaluated residual of exactly zero qualifies: a floating-point certificate, not proof of exact feasibility in real arithmetic. See [Numerical contracts](/concepts/numerical-contracts/).

:::note[Choosing ε]
`reg` is in the units of the cost. Smaller ε needs more sweeps: the first computation on [Getting started](/getting-started/), at ε = 0.1, takes 3612 sweeps; its plan is close to a permutation. If a solve is too slow, raise ε, or use [`emd`](/guides/exact-ot/) when you want the unregularised plan.
:::

## Sinkhorn divergence

`sinkhornDivergence(a, b, MXY, MXX, MYY, { reg, maxIter, tol, epsilonScaling })` computes

`S_ε(α, β) = OT_ε(α, β) − ½ OT_ε(α, α) − ½ OT_ε(β, β)`

from the cost matrices between the supports of `a` and `b` (`MXY`, n × m), of `a` with itself (`MXX`, n × n) and of `b` with itself (`MYY`, m × m). Each `OT_ε` is the transport cost `⟨P, C⟩` of the entropic plan (not the entropic dual), matching POT's `sinkhorn2`.

```js
import { load, pointCloud, pairwiseCost, sinkhornDivergence } from "@topolab/ot";

await load();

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

const { divergence, costXY, costXX, costYY, converged, marginalError, iterations } = sinkhornDivergence(
  a,
  b,
  pairwiseCost(x, y),
  pairwiseCost(x, x),
  pairwiseCost(y, y),
  { reg: 0.05 },
);
console.log(converged, divergence.toFixed(4)); // true, '1.3333'
```

```python title="Python"
import numpy as np
import topolab_ot as ot

x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
y = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
a = np.full(3, 1 / 3)
b = np.full(3, 1 / 3)

d = ot.sinkhorn_divergence(
    a,
    b,
    ot.pairwise_cost(x, y),
    ot.pairwise_cost(x, x),
    ot.pairwise_cost(y, y),
    reg=0.05,
)
# SinkhornDivergenceResult(divergence, cost_xy, cost_xx, cost_yy, converged, marginal_error, iterations)
print(d.converged, f"{d.divergence:.4f}")  # True 1.3333
```

- `OT_ε` here is the transport cost `⟨P_ε, M⟩` of the entropic plan (as POT's `sinkhorn2`), not the objective with the entropy term [@feydy-et-al-2019]. Values differ from GeomLoss, and those positivity and metrisation results are not claimed for it.
- `converged` is true only if all three solves converged and `divergence` is finite; `marginalError` is their largest (`NaN` if any is `NaN`) and `iterations` their sum. Inspect them before using the value.
- The self-terms are solved with a symmetric fixed point (one potential, f = g). `sinkhorn()` sends a symmetric problem (a = b, M = Mᵀ) to the same fixed point, so three `sinkhorn()` calls give the same value in the same number of sweeps and about the same time: `sinkhornDivergence` is a convenience, not a speed-up.
- `method` and `overrelaxation` are not options of `sinkhornDivergence`.

## Memory

`sinkhorn` works against the dense n × m cost matrix, 8·n·m bytes. In the measurements under [Errors and input limits](/concepts/errors-and-limits/) (reg 0.1, tol 1e-6, uniform weights) it completed at n = m = 8192 in Node, Chrome and WebKit and threw `TOO_LARGE` at 16,384. The [WebGPU solver](/guides/sinkhorn-webgpu/) computes the cost on the fly and needs O(n + m) memory.

## Accuracy

On the package's committed fixtures, plans and costs agree with POT `sinkhorn(method='sinkhorn_log')` and `sinkhorn2` to less than 1e-7 in absolute value. This is a finite-corpus comparison, not a uniform error bound.
