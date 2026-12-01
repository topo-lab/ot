---
title: Certificates (emdVerify)
description: What emdVerify checks about an exact transport plan, what it certifies, and how it reports a violation.
---

`emdVerify(a, b, M, result, { tol })` checks the LP-duality certificate of an exact transport result: that the plan is feasible, that it and the dual potentials satisfy complementary slackness, and that the potentials are dual feasible, with tolerances scaled by the costs the plan moves. It runs a check in the Rust core that is separate from the solver's code, and returns `{ ok, reason }`.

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
const { ok, reason } = emdVerify(a, b, M, r); // tol defaults to 1e-9
if (!ok) throw new Error(`certificate failed: ${reason}`);
console.log(ok); // true

// any { plan, cost, u, v } can be checked, for example a result from another solver
const { plan, cost, u, v } = r;
console.log(emdVerify(a, b, M, { plan, cost, u, v }, { tol: 1e-7 }).ok); // true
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
check = ot.emd_verify(a, b, M, r)  # tol defaults to 1e-9
if not check.ok:
    raise RuntimeError(f"certificate failed: {check.reason}")
print(check.ok)  # True

# any mapping (or object) with plan, cost, u and v can be checked, for example a result from another solver
claim = {"plan": r.plan, "cost": r.cost, "u": r.u, "v": r.v}
print(ot.emd_verify(a, b, M, claim, tol=1e-7).ok)  # True
```

## What is checked

With `b' = b · Σa/Σb`, the plan's row sums `r` and column sums `c`, the reduced costs `R_ij = M_ij − u_i − v_j` (evaluated with error-free sums), and

- `S = Σ P_ij |M_ij|`, the cost the plan moves,
- `G = Σ P_ij |R_ij|`, the complementary-slackness gap,
- `V = Σ min(r_i, c_j) · max(0, −R_ij − tol·|M_ij|)`, the dual infeasibility a plan could exploit,

the certificate holds when, in this order:

1. the shapes match, and `plan`, `u`, `v` and `cost` are finite;
2. `|r_i − a_i| < tol·Σa` and `|c_j − b'_j| < tol·Σa` for every i and j, relative to the total mass (for `tol > 0` at least the smallest positive double, so an exact plan passes when `tol·Σa` underflows; `tol = 0` never holds);
3. `P ≥ 0`;
4. `|⟨P, M⟩ − cost| ≤ tol·S`;
5. `G + V ≤ tol·S`.

`reason` names the first condition that fails, and is `""` when `ok` is true.

## What it certifies

When the certificate holds, every plan `Q` with the marginals of `P` satisfies

`⟨P, M⟩ ≤ ⟨Q, M⟩ + tol·(S + ⟨Q, |M|⟩)`

so `P` is optimal up to a tolerance relative to the costs involved. It does not say that `P` equals another optimal plan: an LP can have several.

The certificate is a statement about the plan it is given, for that plan's own marginals. `emd` rounds the masses so that its network simplex runs on integers: its plan's marginals are `a` and `b` exactly when every mass is a whole multiple of the smallest positive one, and within 2⁻⁵² Σa of them otherwise, and its cost is optimal for those marginals. Condition 2 accepts that rounding at the default `tol` whatever the scale of the masses, so `emd`'s own result passes.

## Violations and errors

- A defect of `result`'s values (an entry that is not finite or not a number, a `cost` that is not a number, a wrong length, a negative plan entry, a cost that does not match the plan) is a violation: `ok` is false and `reason` names it. It never throws.
- A `result` that is not an object, that holds a key an `emd` result does not (`cost`, `pivots`, `support`, `mass`, `u`, `v`, `plan`), or whose `plan`, `u` or `v` is not an array or a typed array, is a `TypeError`.
- A problem out of range throws a `RangeError`, as in `emd`: weights that are not finite and non-negative with a positive finite total, masses that differ by more than a relative 1e-9, an `M` of the wrong length or with a non-finite entry, a `tol` that is not finite and non-negative. A certificate cannot normalise an infeasible unequal-mass problem into a different one.

The certificate fails closed: a non-finite input or tolerance is a violation or an error, never a pass.

## Method

Complementary slackness for minimum-cost flow [@ahuja-magnanti-and-orlin-1993, Ch. 9]; the reduced costs use TwoSum, the error-free sum [@knuth-1997, §4.2.2]. The same check certifies `emd`'s output in the package's tests, including randomised property tests and exact optima from integer min-cost flow.
