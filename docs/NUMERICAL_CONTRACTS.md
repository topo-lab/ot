# Numerical contracts and reference checks

CPU arithmetic is f64; WebGPU arithmetic is f32. An iterative solver's
`converged` field records whether the stopping criterion holds at the
requested tolerance. It does not guarantee global optimality. Inspect the
status before using a budget-exhausted result as a solution.

## Returned quantities and stopping rules

For balanced `sinkhorn`, `converged` is true exactly when the reported finite
L1 `marginalError` is at most the requested `tol` and `transportCost` and `dualValue`
are finite (`sinkhornDivergence` and `sinkhornUnbalanced` never report a
result that is not finite as converged either). Cheap iteration residuals
only trigger a full two-marginal check; a failed check resumes iteration within
the existing budget. The same check applies to symmetric solves and
the log fallback of the Sinkhorn–Knopp method. A feasible initial plan can therefore
converge with `maxIter: 0`. With `tol: 0`, only an evaluated residual of exactly
zero qualifies. The marginal-error check uses the same potential absorption, exponentiation
and multiplication as `sinkhornPlan` (Rust `SinkhornResult::plan`), with row and
column sums accumulated sequentially in index order. The pre-absorption
internal kernel plan can round differently,
especially at large cost/regularization ratios. The established internal-kernel
cost arithmetic is retained for kernel solves; it can round differently from
summing `sinkhornPlan`. Cost and residual statistics from the successful
check are reused for reporting.
The warm-started inner solver used by Gromov–Wasserstein checks the plan
it returns and continues if that plan fails the marginal-error check.

The `dualValue` field reports the generalized KL dual
⟨a,f⟩ + ⟨b,g⟩ − ε(ΣP − Σa·Σb) at the returned potentials, including at zero sweeps.
Here Pᵢⱼ = aᵢbⱼ exp((fᵢ+gⱼ−Cᵢⱼ)/ε). The Rust dual divergence combines
three such values. The transport-cost divergence still uses ⟨P,C⟩.
See [Feydy et al. (8–9)](https://arxiv.org/pdf/1810.08278) and
[Séjourné et al. (7)](https://arxiv.org/pdf/1910.12958).

For balanced `GpuSinkhorn`, `stoppingResidual` measures the row error before the
last row update. With `omega = 1`, the returned plan has rows `a` and columns
within that error of `b`, up to f32 rounding. With `omega > 1`, use
`sinkhornPlan` to check both marginals.

The `GpuMatmul` threshold `cpuMaxFlops` applies to host-array calls
`multiply` and `chain`. The default is 2·200³ operations. Zero sends all
such calls to the GPU and `Infinity` sends them to wasm. The `product` method
always runs on the GPU.

Exact transport rescales extreme costs by powers of two and restores the
cost and potentials in the input units. A non-finite reduced cost, cycle
sum or result raises a range error. With `maxPivots = 0`, the default
limit is `max(1000, 100 · (n + m) · max(n, m))`. The last allowed pivot
can finish the solve. Needing another raises an error.

Cost matrix C with entries Cᵢⱼ. Cₓᵧ is the cross cost matrix and Cₓₓ and Cᵧᵧ are the two self cost matrices. TypeScript and Python use M for C, Rust uses cost.

CPU Sinkhorn sums both marginal L¹ errors. The three-term result takes the maximum of the three sums. Gromov–Wasserstein takes the larger side. Barycenter residual is the largest side error across all couplings, including the self-coupling when debiased.

| API | Quantity | How to assess the result |
|---|---|---|
| `emd` | Unregularized transport cost `cost`, the plan (non-zero entries `support`/`mass` and the dense `plan`) and dual potentials `u`, `v` | `emdVerify` checks feasibility (each marginal within `tol · Σa` of the target), complementary slackness and dual feasibility with tolerances scaled by the costs the plan moves; it returns `ok: true` only for a valid certificate at the supplied `tol`, and otherwise names the first violated condition in `reason`. `emd` rounds individual masses within 2⁻⁵² Σa of `a` and `b′ = b × Σa / Σb` before balancing the rounded totals. Its cost is optimal for the plan's marginals |
| `sinkhorn` | Transport cost `transportCost = ⟨P, M⟩` under the entropic plan (no entropy term); dual objective `dualValue` and potentials | Check `converged` (the L1 `marginalError` within `tol`, and `transportCost` and `dualValue` finite) and `marginalError`; regularization changes the problem |
| `sinkhornDivergence` | `divergence = costXY − ½ costXX − ½ costYY`, half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018) from three sharp Sinkhorn costs | `converged` requires all three solves to pass and `divergence` to be finite, `marginalError` is their maximum (`NaN` if any is `NaN`), and `iterations` their sum |
| `wasserstein1d` | `W_p^p`, with `p = 1` by default (POT's `wasserstein_1d`) | Take the p-th root when a distance is needed |
| `slicedWasserstein` | The sliced Wasserstein estimate SWₚ is the pth root of the mean projected Wₚᵖ over the supplied directions. The default is p = 2. (POT's `sliced_wasserstein_distance`) | Supplied directions determine the approximation; `randomDirections` has a deterministic seed and gives the same bits for it wherever it runs (fdlibm's logarithm, not the host's `Math.log`) |
| `sinkhornUnbalanced` | Transport cost `transportCost` and resulting `mass` under KL marginal penalties `regM` | Check status; relaxed marginal equality is part of the problem. `regM = Infinity` is balanced OT and needs equal masses. `converged` also requires a finite `transportCost`, `mass`, `f` and `g` and potentials that resolve ε (`max \|f_i\| + max \|g_j\| < 2⁵² · reg` over the points of positive weight), which fails for `reg / max(M)` below about 1e-16 and for a very large `regM` with unequal masses |
| `barycenter` | Last fixed-support histogram | `converged` requires the L1 histogram `change` and the largest L1 coupling `residual` (rows against each histogram, columns against the barycenter, and for debiasing the self-coupling) to meet `tol`; `maxIter` must be at least 1 |
| `entropicGromovWasserstein` | Gromov–Wasserstein discrepancy `cost = Σ (C1_ik − C2_jl)² P_ij P_kl` at the returned plan | `change` is the Frobenius plan change; `marginalError` is the maximum L1 marginal error. Success also requires the last inner Sinkhorn solve to converge, to a tenth of the previous outer step but not below `tol` (at least 1e-12, at most 1e-4), and the returned plan to be within that tolerance, so a converged plan is feasible to `tol` (to 1e-12 for a smaller `tol`). Convergence does not guarantee a local minimum |
| `diagramWasserstein`, `diagramBottleneck` | Exact Wasserstein distance of order `order` (no default) and bottleneck distance between two persistence diagrams of one homology dimension, with a matching | Exact (no tolerance); `Infinity` only when the essential parts cannot be matched (a finite distance that overflows, such as matched essential points about `1e308` apart, is a `RangeError` for both). Distances between points and to the diagonal are computed without overflow or underflow wherever they are representable; a distance to the power `order` that overflows, or a sum of powers below 2⁻⁹⁴⁰ while the diagrams differ, is a `RangeError` that says so (scale the diagrams, or lower `order`). Powers are musl's `pow` (crate `musl-math`), so `diagramWasserstein` gives the bits and matching of `@topolab/tda`'s (`test/fixtures/diagram_wasserstein_bits.json`, checked natively and in the wasm) |

The wasm exports under `pkg/` are private to the package (no `./pkg/*`
export): the TypeScript API is the only interface, and the JS and wasm of one
build ship together.

The 1D quantile merge retains every positive representable residual mass; a
small mass can still carry a large cost across a distant support gap. Both 1D
and sliced APIs require finite `p >= 1` and reject unrepresentable derived
costs. Sliced costs are averaged without first forming an overflowing sum.
EMD certificates enforce the same relative mass-balance tolerance (1e-9) as
the solver before applying its small target-mass correction; a certificate
cannot normalize an infeasible unequal-mass problem into a different one.
Their marginal conditions are relative to the total mass, `|r_i − a_i| <
tol · Σa` (at least the smallest positive double when `tol > 0`), so they do
not depend on the scale of the masses; `tol = 0` never holds.
Pairwise costs reject non-finite coordinates, a non-finite Minkowski exponent
and costs that overflow or underflow to zero. `"minkowski"` is the p-norm distance
`(Σ_k |x_k − y_k|^p)^(1/p)` (SciPy's `cdist`, POT's `ot.dist`; the `W_p`
ground cost is its p-th power, which the caller takes). It is computed with
every term scaled by the pair's largest coordinate difference, so it is
refused only when the distance itself exceeds the largest double (at most
`d^(1/p)` times that difference), and a large `p` neither overflows above
distance 1 nor underflows to 0 below it. The Euclidean distance remains
`1e200` for points that far apart, even though its square overflows.

## Scope and comparison evidence

Plain barycenters and the ordinary CPU solver fixtures keep their existing
POT/SciPy comparison gates. The comparison with POT uses an **absolute**
difference: every plan entry, transport cost and barycenter entry of the
committed fixtures differs from POT's by less than 1e-7 in absolute value, which
is not a relative bound (the gates are in `crates/ot-core/tests/oracle.rs` of the
source repository). These are finite-corpus tests, not uniform error
bounds over arbitrary inputs. Exact EMD additionally has independently checked
LP feasibility and duality certificates, including randomized property tests,
and exact optima from integer min-cost flow.

Debiased barycenters remain **experimental**. On smooth histograms with 3 and
5 support points at regularization 0.01 and 0.05, the cases that converge
agree with POT's `barycenter_debiased` to 1e-7; cases that do not converge
within the budget differ by up to about 2e-4. Small-support agreement does not
establish general debiased stability: check `converged`.

Entropic GW remains **experimental and nonconvex**. Twelve POT comparisons use
2/3-point structures, two regularizations and three shared feasible initial
plans (product, diagonal, reversed diagonal). Full plans and independently
summed O(n^4) objectives agree to 1e-8 on this corpus, with the default mixed
precision (f32 gradient products for the early outer steps). Distinct
initializations can converge to distinct stationary results; product
initialization alone is insufficient evidence. `initialPlan` permits a
reproducible comparison; `innerMaxIter` makes an exhausted inner budget
observable. Non-unit mass uses the normalized product initialization
`a*b/totalMass`.

Structure matrices for GW must be finite and symmetric. The experimental
solvers reject nonfinite controls and numerical overflow in derived
kernels/objectives. JS dimension and iteration controls reject fractional
values and u32 wraparound with a `RangeError` instead of allowing WASM
conversion to truncate them. Barycenter input histograms must have equal mass; a zero-weight
histogram is checked like the others and then not iterated, so the result is
that of the other histograms, bit for bit.

WebGPU's current parity gate allows 2e-3 relative transport-cost difference
from CPU f64 on its named scenarios. This is a tested gate, not a universal
f32 accuracy bound. Scale coordinates and regularization sensibly; inspect
convergence, especially near underflow. Existing f32 range checks, bounded
epsilon schedules and buffer cleanup remain required.
GPU solve controls are validated before buffer allocation: integer dimensions,
budgets, check intervals and level sweeps, finite nonnegative stopping
tolerances, a scaling ratio of 0 or in (0,1), a positive KL penalty `regM`
(or Infinity for balanced OT), and relaxation in [1,2); each failure is a
`RangeError` naming the option, as are a squared diameter whose ratio to `reg`
overflows f32 and buffers above the device's limits. An unknown key of the
options or of the problem is a `TypeError`. Balanced source/target masses must agree within the same
relative 1e-9 input tolerance as the CPU, plus the f32 rounding of
`Float32Array` weights (2⁻²⁴ of that side's total); a finite `regM` permits
unequal masses. For balanced OT, `converged` also requires the plan's mass to
be within `tol` of the total of `a`. The CPU and GPU ε schedules have at most 1024 levels,
and the CPU rejects a scaling ratio outside 0 or (0,1) as the GPU does.

## Platforms tested

Every bound above was checked on one Apple M2 Ultra (macOS, arm64): native Rust
tests, Node 24.4 with the built wasm, and headless Chrome with WebGPU (Metal) for
the f32 parity gate. The input-size measurements also ran in Chrome for Testing and
Playwright WebKit on that machine, and the package's test suite ran in a
linux/amd64 container under Rosetta on it. Where a statement says that results do not
depend on the host (`randomDirections`, the diagram distances), it was checked
against recordings made on arm64 and x86-64, not on every platform. Not tested: Windows,
Linux on x86-64 hardware (continuous integration is off), Android, Safari and
Firefox, the iOS Simulator and physical iPhones and iPads, and GPUs or drivers
other than Apple's Metal in Chrome.

## Fresh references and other checks

In a checkout of the source repository:

```sh
python -m pip install -r scripts/requirements-oracles.txt
python scripts/check_python_oracles.py
```

In the source repository, the runner generates the 97 ordinary POT/SciPy/GUDHI/networkx cases and the
experimental corpus in a temporary directory, copies the recorded
far-pair plans (`emd_far_pair.json`, which no Python library produces), then
compares them through the current built WASM and TypeScript package. It
preserves committed fixtures. The manual CI `oracle-check` job performs this
after downloading that run's built package; local success and remote CI
success are separate evidence.

Run native Rust unit/property/validation/API tests, real wasm-bindgen tests in
Node, package tests, typechecks and clippy with the commands in the source
repository's contributor guide.
Rust's line coverage gate (at least 95%) excludes the thin `lib.rs` JS wrappers, which
must run as actual WASM. High coverage does not establish mathematical
correctness; it complements the independent comparisons and certificates.

References: [POT barycenters](https://pythonot.github.io/gen_modules/ot.bregman.html),
[POT Gromov–Wasserstein](https://pythonot.github.io/gen_modules/ot.gromov.html).

## Diagram Wasserstein size limit

The dense finite-point problem requires `(n + 1) * (m + 1)` cost entries.
At most 16,777,216 entries are accepted (128 MiB of f64 costs, plus solver
workspace; about 4,096 finite points per side). Larger requests throw a
`RangeError` before the matrix allocation, whose message gives the count and
the limit and says to use fewer points or `diagramBottleneck`.
Essential-only and one-sided diagrams do not allocate that matrix and are
not subject to this dense limit. Exactness is unchanged for accepted inputs.
This is a fixed size limit (the error is a `RangeError` without a code, not
`TOO_LARGE`), not a promise that all accepted inputs fit on every device; use `unload()` to release an instance's high-water memory.

## WebAssembly allocation failure and recovery

Every engine call is guarded, including the CPU preprocessing calls the WebGPU
solver uses. A wasm-only global allocator delegates to Rust's current `System`
allocator. On a null allocation or realloc it writes requested bytes, alignment,
function id, current large-stage id and committed wasm pages into a fixed static
record before Rust aborts with `unreachable`. No string or heap allocation is
needed to write the record. Core numerical algorithms retain their ordinary
allocations.

The JavaScript call boundary reads that record from the trapped instance,
replaces the instance synchronously using its already compiled
`WebAssembly.Module`, and throws `RangeError` with `code: 'TOO_LARGE'`.
Recovery does not fetch or compile the module again. The next small call works
without `load()`. A trap with an empty allocation record is an internal `Error`
with the original `WebAssembly.RuntimeError` as its cause, after recovery. All
raw instance handles become invalid; old finalizers cannot free pointers in the
replacement instance. Already copied results survive.

`CapacityError.details` includes `function`, `phase`, `requestedBytes`, `input`,
`parameters`, `memoryBytes`, `committedBytes`, `limitBytes` and
`allocationLimitBytes`. Recorded allocator failures additionally give `alignment`.
Phase `allocator` means the precise internal structure is unknown; the named
phases are `input-copy`, `output-copy`, `input validation`, `cost matrix`,
`transport plan`, `transport solver`, `sorted samples`, `projections`,
`directions`, `matrix product` (the wasm path of `GpuMatmul`) and `result`. `requestedBytes` is the requested total buffer
capacity, including on realloc. `memoryBytes` and `committedBytes` are committed
linear memory, including freed allocator space; live usage is unknown. The error
message states both the module maximum (4 GiB in this build) and, when relevant,
the wasm32 per-allocation ceiling (`isize::MAX`, 2,147,483,647 bytes).
`functionId`, `phaseId`, `recoveryMilliseconds` and `inUseBytes` (always `null`)
are internal diagnostics, not part of the stable API.

Input-copy reservations and checked result-copy failures can throw the same
error without replacing the instance. Messages use binary sizes such as
`1.00 GiB requested; 1.00 GiB committed (live usage unknown) of a 4.00 GiB maximum`;
exact byte counts remain in details.

Where a growth model is available, `details.estimatedMaxInput` is a rounded-down
fresh-instance estimate, labelled by `estimateUnit` and (for matrices)
`estimatedInputShape`. `estimateMethod` states the growth, failed-request scaling,
working-set allowance and exclusions. `capacityReference`, when present, is the
largest size a benchmark run completed at the explicitly labelled uniform-data
parameters. It is not a universal input limit. Discard retained handles before
retrying; fragmentation and later data-dependent reductions can lower capacity.
Tests execute every offered estimate in a real 64 MiB variant. A single-buffer
ceiling in `capacityEstimate` remains distinct from this estimate. See
[FIT_ESTIMATES.md](FIT_ESTIMATES.md) for the per-export laws and omissions.

Native Rust allocation failure follows the OS: infallible allocation failure
aborts the process, and the OS may kill it. Existing fallible `Result` refusals
remain where already present; there is no package-wide native recovery promise.
Native builds have no wasm32 address-space limit. This contract covers a live
JavaScript host and WebAssembly memory exhaustion. It cannot recover an OS kill,
a JavaScript engine terminating on host heap exhaustion, or failure to allocate
even the replacement instance and its JavaScript error object. GPU device-memory
errors keep their own contract: a buffer above the device's limit is a
`RangeError` without a code. The wasm allocator record is for single-threaded,
unshared-memory builds.

## Checked WebAssembly capacity overflow

Large up-front vector reservations, repeated buffers, resizes and known-length
collections check their byte count before Rust constructs a wasm32 Layout.
The arithmetic is wide before multiplication or narrowing. A refusal records
requested bytes, alignment, phase and committed pages without allocating, then
uses the existing instance-recovery path. It reports `RangeError` with
`code: 'TOO_LARGE'`, `details.capacityOverflow: true`, and `allocationLimitBytes`
of 2,147,483,647 bytes as the single-allocation ceiling (or a lower module
maximum in `limitBytes`). Amortized reserves also check the capacity a `Vec` would
request after doubling. A buffer that grows past that ceiling where its growth is
not checked is refused by Rust's standard library before any allocation, without
its size. A panic hook in the module records it, and it is reported the same way,
with `details.capacityOverflow: true`, `alignment` 0 and `requestedBytes`
2,147,483,648, the smallest size refused; the message says
`at least 2.00 GiB requested`. Unknown traps with neither record remain internal
errors. Existing native allocation calls and numerical fixtures are unchanged;
native infallible OOM may still abort.

The checked ceiling describes one buffer, not the whole live working set. A live
JS host and memory for recovery are still required; this does not promise
survival of host heap termination or an OS kill.
