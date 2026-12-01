---
title: Barycenters
description: Fixed-support entropic barycenters by iterative Bregman projection, plain (stable) or debiased (experimental).
---

`barycenter(hists, n, M, weights, { reg, maxIter, tol, debiased })` computes the fixed-support entropic barycenter of k histograms on n common support points:

`p = argmin_p Σ_k λ_k OT_ε(p, b_k)`

where `hists` holds the histograms `b_1 … b_k` as a k × n row-major array, all of one mass, `M` is the n × n cost matrix between the support points and `weights` holds `λ_1 … λ_k`: non-negative with a positive total, and normalised to sum 1, so only their ratios matter (`[1, 1]` gives the same barycenter as `[0.5, 0.5]`).

```js
import { barycenter, load, pairwiseCost, pointCloud } from "@topolab/ot";

await load();

const support = pointCloud([[0], [1], [2], [3]]); // n = 4 points on the line
const M = pairwiseCost(support, support); // 4 × 4
const b1 = [0.5, 0.5, 0, 0];
const b2 = [0, 0, 0.5, 0.5];
const hists = new Float64Array([...b1, ...b2]); // k × n = 2 × 4, row-major

const r = barycenter(hists, 4, M, [0.5, 0.5], { reg: 0.1, tol: 1e-6 });
// { barycenter, iterations, converged, change, residual }
if (!r.converged) throw new Error(`barycenter did not converge: residual ${r.residual}`);
console.log(r.converged, r.iterations); // true, 2805
console.log(Array.from(r.barycenter, (v) => Number(v.toFixed(4)))); // [0, 0.5, 0.5, 0]
```

```python title="Python"
import numpy as np
import topolab_ot as ot

support = np.array([[0.0], [1.0], [2.0], [3.0]])  # n = 4 points on the line
M = ot.pairwise_cost(support, support)  # (4, 4)
b1 = [0.5, 0.5, 0, 0]
b2 = [0, 0, 0.5, 0.5]
hists = np.array([b1, b2])  # (k, n) = (2, 4)

r = ot.barycenter(hists, M, [0.5, 0.5], reg=0.1, tol=1e-6)
# BarycenterResult(barycenter, iterations, converged, change, residual)
if not r.converged:
    raise RuntimeError(f"barycenter did not converge: residual {r.residual}")
print(r.converged)  # True
print(r.barycenter.round(4).tolist())  # [0.0, 0.5, 0.5, 0.0]
```

## Plain IBP (stable)

The default is iterative Bregman projection [@benamou-et-al-2015; @cuturi-and-doucet-2014] on the kernel `exp(−C/ε)` with the counting reference measure, POT's convention, in the geometric-mean form of POT's `bregman.barycenter`. Each problem runs on a stabilised kernel as in `sinkhorn` [@schmitzer-2019], with over-relaxation and a log-domain fallback. On the package's committed fixtures, barycenters agree with POT `bregman.barycenter` to less than 1e-7 in absolute value.

## Debiased (experimental)

`debiased: true` computes the debiased barycenter [@janati-cuturi-and-gramfort-2020], which removes the entropic shrinkage, in the log domain.

:::caution[Experimental]
The debiased barycenter is outside the 1e-7 agreement with POT stated for plain IBP. It agrees with POT's `barycenter_debiased` to 1e-7 on small smooth 1-D cases (3 and 5 support points, ε = 0.01 and 0.05) that converge, and differs by up to about 2e-4 on cases that do not converge within the budget. Check `converged` on your data.
:::

## Options

| Option     | Meaning                                                                           | Default |
| ---------- | --------------------------------------------------------------------------------- | ------- |
| `reg`      | Entropic regularisation ε > 0. Required.                                          | —       |
| `maxIter`  | Most iterations, an integer ≥ 1; `maxIter: 0` is an error.                        | 10000   |
| `tol`      | Tolerance on both the histogram change and the coupling residual, finite and ≥ 0. | 1e-10   |
| `debiased` | The debiased barycenter (experimental).                                           | `false` |

## The result

| Field        | Meaning                                                                                                      |
| ------------ | ------------------------------------------------------------------------------------------------------------ |
| `barycenter` | The last iterate (length n): a solution only when `converged`.                                               |
| `iterations` | Iterations performed.                                                                                        |
| `converged`  | True only when `change` and `residual` both met `tol`.                                                       |
| `change`     | L¹ change of the histogram in the last iteration; `Infinity` after a single one.                             |
| `residual`   | Largest L¹ marginal residual of the couplings (and, debiased, of the self-coupling) at the returned iterate. |

When `maxIter` runs out, `barycenter` returns the last iterate with `converged: false`. The example above with the default `tol: 1e-10` instead of `1e-6` is such a case: after 10,000 iterations its residual is about 1.2e-7 (with `tol: 1e-6` it converges in 2,805 iterations). Histograms of different masses are an error; zero-weight histograms do not contribute to the geometric mean.
