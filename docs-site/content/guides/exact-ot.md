---
title: Exact OT
description: The transportation LP by network simplex, with square equal-mass problems solved first as assignments.
---

`emd(a, b, M, { maxPivots })` solves the transportation LP exactly: the minimum of `⟨P, M⟩` over the plans `P ≥ 0` whose row sums are `a` and column sums are `b`. It works at any cost scale and returns the plan, its cost and the dual potentials.

```js
import { load, pointCloud, pairwiseCost, emd, emdVerify } from "@topolab/ot";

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

const r = emd(a, b, M);
// { cost, pivots, support, mass, u, v, plan }
// pivots is 0: n = m with equal weights, solved as an assignment
console.log(r.cost.toFixed(6), r.pivots); // '1.333333', 0
// flat indices i·m + j of the non-zero entries
console.log(r.support); // [0, 4, 8]

const { ok, reason } = emdVerify(a, b, M, r); // LP-duality certificate, tol 1e-9 by default
if (!ok) throw new Error(`emd result failed certification: ${reason}`);
console.log(ok); // true
```

```python title="Python"
import numpy as np
import topolab_ot as ot

x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
y = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
a = np.full(3, 1 / 3)
b = np.full(3, 1 / 3)
M = ot.pairwise_cost(x, y)

r = ot.emd(a, b, M)
# EmdResult(cost, pivots, support, mass, u, v, plan)
# pivots is 0: n = m with equal weights, solved as an assignment
print(f"{r.cost:.6f}", r.pivots)  # 1.333333 0
# flat indices i * m + j of the non-zero entries
print(r.support.tolist())  # [0, 4, 8]

check = ot.emd_verify(a, b, M, r)  # LP-duality certificate, tol 1e-9 by default
if not check.ok:
    raise RuntimeError(f"emd result failed certification: {check.reason}")
print(check.ok)  # True
```

## Two algorithms, one result

- **Assignments.** When n = m ≤ 512 and the masses are equal, `emd` first solves the problem as an assignment by shortest augmenting paths [@jonker-and-volgenant-1987]. The assignment is kept only with an exact LP certificate; `pivots` is then 0.
- **Network simplex.** Otherwise `emd` runs a primal network simplex [@orlin-1997] from a greedy feasible forest, with integer masses, block-search pivoting [@grigoriadis-1986] and spanning-tree indices [@kennington-and-helgason-1980]. A pivot is taken only when the cycle's reduced cost, summed from the cycle's own costs with error-free sums, is certainly negative. The pivot's tree update is derived from LEMON 1.3.1's `NetworkSimplex` (see [Licences](/licences/)).

## The result

| Field     | Meaning                                                                                                            |
| --------- | ------------------------------------------------------------------------------------------------------------------ |
| `cost`    | The optimal cost `⟨P, M⟩`.                                                                                         |
| `pivots`  | Network simplex pivots; 0 when the assignment search solved the problem.                                           |
| `support` | `Uint32Array` of the flat indices `i·m + j` of the plan's non-zero entries, increasing; at most n + m − 1 of them. |
| `mass`    | The plan's entries at `support`.                                                                                   |
| `u`, `v`  | Dual potentials on the sources (length n) and targets (length m).                                                  |
| `plan`    | The dense n × m plan.                                                                                              |

The result is a plain object: a spread, `structuredClone` and `postMessage` keep every field. `mass`, `u`, `v`, `plan` and `support` are views of one buffer, so transferring `plan.buffer` transfers all five.

## Inputs

- `a` and `b` must be finite and non-negative with equal total mass, to a relative 1e-9; they need not sum to 1.
- `M` has length n·m and finite entries.
- The plan's marginals are `a` and `b` exactly when every mass is a whole multiple of the smallest positive one (uniform masses, for example), and within 2⁻⁵² Σa of them otherwise.
- `maxPivots` caps the network simplex pivots as a guard against a defect; reaching it throws an `Error`. The default 0 means `100 · (n + m) · max(n, m)`. Termination does not depend on it: it follows from strongly feasible trees.

## Memory

`emd` works against the dense n × m cost matrix, 8·n·m bytes: 32 MiB at n = m = 2048 and 512 MiB at n = m = 8192. In the measurements under [Errors and input limits](/concepts/errors-and-limits/), `emd` completed at n = m = 8192 in Node, Chrome and WebKit and threw `TOO_LARGE` at 16,384 (see [Errors and input limits](/concepts/errors-and-limits/)).

## When to use it

Use `emd` for the exact plan, a sparse coupling or a certificate. For smooth potentials, a dense plan, unbalanced mass or a divergence, use [entropic OT](/guides/sinkhorn-cpu/). Above a few thousand points per side, the [WebGPU solver](/guides/sinkhorn-webgpu/) is the path that does not store the n × m matrix.

The certificate that `emdVerify` checks is described in [Certificates](/guides/certificates/).
