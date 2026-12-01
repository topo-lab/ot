---
title: Gromov–Wasserstein (experimental)
description: Entropic Gromov–Wasserstein between two spaces given by symmetric structure matrices with no shared embedding, in POT's argument order.
---

:::caution[Experimental]
`gromovWasserstein` may change or go away in any release. The problem is non-convex: the result is a stationary point that depends on the initial plan, not a global optimum.
:::

`gromovWasserstein(C1, C2, a, b, { reg, maxIter, tol, innerMaxIter, initialPlan })` compares two spaces that share no embedding, each given by a symmetric structure matrix: `C1` (n × n) holds, for example, the distances between the source's points, with weights `a`, and `C2` (m × m) those of the target, with weights `b`. Both matrices must be symmetric (within 1e-12 relative). It minimises the square-loss objective

`Σ_ijkl (C1_ik − C2_jl)² P_ij P_kl`

over couplings `P` of `a` and `b` [@mémoli-2011], by a projected-gradient scheme [@peyré-cuturi-and-solomon-2016]: each outer step solves an entropic OT problem whose cost is the gradient of the objective, computed with two matrix products instead of O(n²m²) work.

```js
import { gromovWasserstein, load, pairwiseCost, pointCloud } from "@topolab/ot";

await load();

const X = pointCloud([[0], [1], [3]]); // source, on the line
const Y = pointCloud([
  [0, 0],
  [2, 0],
  [0, 1],
]); // target, in the plane
const C1 = pairwiseCost(X, X, { metric: "euclidean" }); // 3 × 3, symmetric
const C2 = pairwiseCost(Y, Y, { metric: "euclidean" });
const a = [1 / 3, 1 / 3, 1 / 3];
const b = [1 / 3, 1 / 3, 1 / 3];

const gw = gromovWasserstein(C1, C2, a, b, { reg: 0.2 }); // POT's argument order
// { cost, plan, iterations, converged, change, marginalError }
if (!gw.converged) throw new Error(`not converged: change ${gw.change}`);
console.log(gw.converged, gw.cost.toFixed(4)); // true, '0.1303'
```

```python title="Python"
import numpy as np
import topolab_ot as ot

X = np.array([[0.0], [1.0], [3.0]])  # source, on the line
Y = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])  # target, in the plane
C1 = ot.pairwise_cost(X, X, metric="euclidean")  # (3, 3), symmetric
C2 = ot.pairwise_cost(Y, Y, metric="euclidean")
a = np.full(3, 1 / 3)
b = np.full(3, 1 / 3)

gw = ot.gromov_wasserstein(C1, C2, a, b, reg=0.2)  # POT's argument order
# GromovResult(cost, plan, iterations, converged, change, marginal_error)
if not gw.converged:
    raise RuntimeError(f"not converged: change {gw.change}")
print(gw.converged, f"{gw.cost:.4f}")  # True 0.1303
```

## Options

| Option         | Meaning                                                                 | Default      |
| -------------- | ----------------------------------------------------------------------- | ------------ |
| `reg`          | Entropic regularisation ε > 0 of the inner Sinkhorn solves. Required.   | —            |
| `maxIter`      | Most outer iterations (an integer ≥ 0).                                 | 1000         |
| `tol`          | Stop when the Frobenius norm of the plan's change is at most `tol`.     | 1e-9         |
| `innerMaxIter` | Most sweeps of each inner Sinkhorn solve (an integer ≥ 0).              | 1000         |
| `initialPlan`  | A coupling of `a` and `b` (n × m) to start from instead of `a bᵀ / Σa`. | product plan |

## The result

| Field           | Meaning                                                                       |
| --------------- | ----------------------------------------------------------------------------- |
| `cost`          | The square-loss objective at the returned plan (not its square root).         |
| `plan`          | The coupling (n × m).                                                         |
| `iterations`    | Outer iterations.                                                             |
| `converged`     | An f64 outer step met `tol` with a converged inner solve and a feasible plan. |
| `change`        | Frobenius norm of the last outer step; `Infinity` when none ran.              |
| `marginalError` | Largest L¹ error of the plan's row and column marginals.                      |

## Behaviour

- `C1` and `C2` must be finite and symmetric.
- Each inner Sinkhorn solve is warm-started from the previous step's potentials and runs to an L¹ marginal error of a tenth of the previous outer step, but never below `tol` (nor below 1e-12) and never above 1e-4. `converged` also requires the last inner solve to converge and the returned plan's marginals to be within that tolerance, which by then is `tol` itself, so a loose outer `tol` cannot hide an inner solve that ran out of sweeps. An exhausted `innerMaxIter` keeps `converged` false.
- The early outer steps use f32 gradient products; the solve finishes in f64.
- Different `initialPlan`s can reach different stationary points; pass one for a reproducible comparison. With non-unit mass the default start is the normalised product `a bᵀ / Σa`.

## Accuracy

The comparison with POT `entropic_gromov_wasserstein` uses twelve cases: 2- and 3-point structures, two regularisations and three shared feasible initial plans (product, diagonal, reversed diagonal). On this corpus the full plans and independently summed O(n⁴) objectives agree to 1e-8; the package's gate on `cost` is about 1e-4 relative. Distinct initial plans can converge to distinct stationary results.
