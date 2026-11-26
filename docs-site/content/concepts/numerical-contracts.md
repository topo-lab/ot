---
title: Numerical contracts
description: What each result certifies, the precision of each path, and the comparisons with independent references.
---

CPU arithmetic is f64; WebGPU arithmetic is f32. An iterative solver's `converged` field certifies its stopping rules on this problem and tolerance. It is not a general accuracy or global optimality certificate: inspect the status before using a budget-exhausted result as a solution.

## What each result is, and how to assess it

| Function                                  | Quantity                                                                                                                                 | How to assess the result                                                                                                                                                                                                                                              |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `emd`                                     | Unregularised transport cost `cost`, the plan (non-zero entries `support` and `mass`, and the dense `plan`) and dual potentials `u`, `v` | `emdVerify` checks feasibility, complementary slackness and dual feasibility with tolerances scaled by the costs the plan moves; see [Certificates](/guides/certificates/)                                                                                            |
| `sinkhorn`                                | Transport cost `cost = ⟨P, M⟩` under the entropic plan (no entropy term); the dual objective `dualValue` and the potentials              | Check `converged` (the L¹ `marginalError` within `tol`, and `cost` and `dualValue` finite) and `marginalError`; regularisation changes the problem                                                                                                                    |
| `sinkhornDivergence`                      | `divergence = costXY − ½ costXX − ½ costYY`, from the transport costs of the three solves                                                | The transport-cost form, not the dual-objective form; `converged` requires all three solves and a finite `divergence`, `marginalError` is their maximum (`NaN` if any is `NaN`), `iterations` their sum                                                               |
| `wasserstein1d`                           | `W_p^p`, p = 1 by default                                                                                                                | Take the p-th root when a distance is needed                                                                                                                                                                                                                          |
| `slicedWasserstein`                       | `W_p`: the p-th root of the mean of `W_p^p` over the supplied projections, p = 2 by default                                              | The supplied directions determine the approximation                                                                                                                                                                                                                   |
| `sinkhornUnbalanced`                      | Transport cost `cost` and the plan's `mass` under KL marginal penalties `regM`                                                           | Check the status; relaxed marginals are part of the problem. `regM: Infinity` is balanced OT and needs equal masses. `converged` also requires a finite `cost`, `mass`, `f` and `g` and potentials that resolve ε; see [Unbalanced OT](/guides/unbalanced/#behaviour) |
| `barycenter`                              | The last fixed-support histogram                                                                                                         | `converged` requires the L¹ histogram `change` and the largest L¹ coupling `residual` to meet `tol`; `maxIter` must be at least 1                                                                                                                                     |
| `gromovWasserstein`                       | Square-loss objective `cost` and a local plan                                                                                            | `change` is the Frobenius plan change, `marginalError` the largest L¹ marginal error. Success also requires the last inner solve to converge and the plan to be within its tolerance. Not a square-root distance, not a global minimum                                |
| `diagramWasserstein`, `diagramBottleneck` | Exact distances with a matching                                                                                                          | Exact, no tolerance; `Infinity` only when the essential parts cannot be matched (a finite distance that overflows is a `RangeError`)                                                                                                                                  |

## Sinkhorn's stopping certificate

For balanced `sinkhorn`, `converged` is true exactly when the reported finite L¹ `marginalError` is at most `tol` and `cost` and `dualValue` are finite (`sinkhornDivergence` and `sinkhornUnbalanced` never report a result that is not finite as converged either). Cheap iteration residuals only trigger a full two-marginal check; a failed check resumes iteration within the existing budget. The same certification applies to symmetric solves and to the log fallback of the dense method, so a feasible initial plan can converge with `maxIter: 0`. With `tol: 0` only an evaluated residual of exactly zero qualifies.

This is a numerical residual certificate, not proof of exact feasibility in real arithmetic. It uses the same potential absorption, exponentiation and multiplication as `sinkhornPlan`, with row and column sums accumulated sequentially in index order. It does not certify the internal kernel plan before absorption, which can round differently at large cost-to-regularisation ratios; `cost` keeps the internal-kernel arithmetic and can round differently from summing `sinkhornPlan`.

## Precision

- **CPU: f64.** The Rust core forbids unsafe code, has no dependency outside its own workspace, and returns an error instead of panicking on invalid input: every solver validates its arguments, including lengths that are products of sizes (checked in 64 bits), non-finite controls, ε schedules over 1024 levels and costs or kernels that overflow.
- **WebGPU: f32.** Scale coordinates to O(1) and keep `ε / max C ≳ 1e-4`. The parity gate allows 2e-3 relative transport-cost difference from the f64 solver on its named scenarios; the measured differences were within 1e-5. A tested gate, not a universal f32 bound.
- **Bits.** Hot loops sum in a source-fixed order, so the vectorised `exp`, the reductions and the matrix product give the same bits natively and in wasm. `randomDirections` (fdlibm's logarithm) and `diagramWasserstein` (musl's `pow`) use no host math library, so their bits do not depend on the host (checked on arm64 against an x86-64 recording). The other `exp`, `ln` and `pow` calls use the platform's libm, so their last bits can differ between a native build and the wasm.

## Costs

- `"minkowski"` is the p-norm distance `(Σ_k |x_k − y_k|^p)^(1/p)`, as SciPy's `cdist` and POT's `ot.dist`; the `W_p` ground cost is its p-th power, which the caller takes. It is computed with every term scaled by the pair's largest coordinate difference, so it is refused only when the distance itself exceeds the largest double.
- The squared and plain Euclidean costs are refused when the sum of squares overflows (points `1e200` apart).
- Non-finite coordinates and a non-finite Minkowski exponent are refused.

## Comparisons with independent references

Each solver is compared with an independent reference on recorded cases. The comparison is finite: it shows agreement on those cases, not on every input.

- CPU solvers other than Gromov–Wasserstein agree with POT to less than 1e-7 in absolute value on the committed fixtures: plans, costs and barycenters. This is an absolute bound, not a relative one.
- Exact EMD also has independently checked LP feasibility and duality certificates, randomised property tests and exact optima from integer min-cost flow.
- The persistence-diagram distances agree with GUDHI to 1e-12 relative (`W_q`) and with GUDHI and Hera to 4 ulp (bottleneck).
- Entropic Gromov–Wasserstein (experimental): 12 POT comparisons with shared initial plans; see [Gromov–Wasserstein](/guides/gromov-wasserstein/#accuracy).
- Debiased barycenters (experimental): 15 accepted small-support POT references, not under the 1e-7 claim; see [Barycenters](/guides/barycenters/#debiased-experimental).
- WebGPU Sinkhorn: the f64 CPU solver on parity scenarios in headless Chrome; see [Performance](/concepts/performance/#webgpu-parity).

The oracles are POT, SciPy, GUDHI, Hera and networkx, pinned in the source repository's test requirements.
