# Sinkhorn performance investigation — 2026-10-13

Status on 2026-10-15: the six commits of this experiment were landed on main
together, with the certification of `a2ddd7a` (the `converged` change in
`docs/DEVELOPMENT_HISTORY.md`), on branch `land/sinkhorn-certified`. The warnings below
about `1d9e223` alone describe that commit before certification; they do not
describe main. The current contract is `docs/NUMERICAL_CONTRACTS.md`. The
`_scratch/` paths below are outside this repository and are not published.
The text below is the record as written during the experiment.

This is a local experiment on `perf/sinkhorn-20261013`, based on main
`a7df03e`. It does not alter the prepared release or the main checkout.
The original two source changes must be assessed separately. The convergence
correction described below is a subsequent change; the earlier measurements
and status discrepancy remain historical evidence for commit `1d9e223`.

## Follow-up: full residual certification

### Subsequent final-statistics reuse

Quiet measurements of `a2ddd7a` found the certified 2048×2048 solve plus plan
regressed from 88.21 ms to 100.87 ms with the same 29 iterations. Certification
and reporting each scanned the final plan. The run now returns its final
certificate's statistics for reporting, removing the second scan. Statistics
are carried in a per-run result, never cached across mutable solver states or
caller inputs. Failed certificates are discarded and iteration continues;
the materialized warm-plan path retains its existing certificate arithmetic.

A tests-first scan-count regression failed with two scans and now passes with
one. Additional tests compare returned statistics to fresh final-state
recomputation across zero/one/full budgets, tight tolerances, epsilon levels,
fallback and repeated state use. All 152 native tests and 110 package tests
pass; the 1,104-case WASM comparison to `a2ddd7a` is bitwise identical in every
output, including status and iteration counts. Clippy and formatting pass.
The final quiet rerun is recorded below.

The proposed const-generic-to-bool coverage experiment was rejected and
reverted: it preserved all numerical bits but still missed the same summary
line. The initial statistics-reuse coverage run reported 6,931/6,932 lines
(99.99%), all 554 functions and 99.80% regions. That run failed the unchanged
100% coverage gate; no exemption or threshold reduction was introduced. Follow-up
artifacts have the `stats-` prefix; `COVERAGE-DIAGNOSIS.md` records the
unsuccessful coverage experiment and source-attribution limits.

The remaining coverage discrepancy is now attributed to LLVM's aggregation:
[`LineCoverageInfo::merge`](https://github.com/llvm/llvm-project/blob/llvmorg-22.1.8/llvm/tools/llvm-cov/CoverageSummaryInfo.h#L78-L81)
takes the maximum covered-line count across function instances, rather than
the union of covered source locations. The two `LogState::iterate_dense`
instances each cover 66/67 lines but miss different lines: the integration
instance misses failed-certificate continuation (line 1064 at `09ac271`),
while the unit instance misses column-underflow fallback (line 1049).
The summary therefore remains 66/67 although merged source/LCOV covers both.
A unit regression for dense column underflow and its returned certificate
now covers both branches within one instance. The unchanged strict gate passes
on a fresh target: **6,954/6,954 lines (100%)**, all 556 functions, 99.80%
regions, and all 153 native tests. Clippy and formatting also pass. This is a
test-only correction; production source and the optimized WASM binary remain
identical to `09ac271`. The immutable `certified-stats/` benchmark snapshot is
unchanged. The earlier failed gate remains recorded as historical evidence.

### Final quiet rerun — 2026-10-14

The optimized snapshot matches production commit `09ac271`; test/docs-only
commit `fba9404` changes no production source or WASM bytes. Eleven alternating
paired rounds compare the fresh main build `a7df03e` with this candidate:

| Matrix | Main solve + plan | Candidate solve + plan | Speedup | Iterations in both |
| --- | ---: | ---: | ---: | ---: |
| 8×8 | 17.701 us | 12.635 us | 1.401x | 41 |
| 128×128 | 494.856 us | 420.759 us | 1.176x | 34 |
| 2048×2048 | 85.902 ms | 85.670 ms | 1.003x | 29 |

The large case is effectively unchanged within timing variation: removing the
duplicate final scan resolves the prior certification regression without
relaxing the residual check. The plan-only timings are also effectively
unchanged; the small/medium benefit comes from the solve.

A separate nine-round comparison on the existing 8×8 fixture measured
12.683 us for WASM solve plus plan and 16.283 us for Julia's existing
OptimalTransport adapter, a 1.284x advantage for this candidate on this case.
Cost and marginal agreement checks passed. This does not establish a universal
competitor ranking or change the prepared release.

Node 24.4.0, Apple M2 Ultra, Binaryen 123, regularization 0.05, tolerance 1e-9,
and maximum sweeps 100,000. The existing quiet gate required three consecutive
one-minute load averages below 6, then sampled throughout each run: paired
Sinkhorn 3.940–4.214; Julia comparison 3.196–3.301. No unrelated job was stopped.
The optimized WASM SHA256 is
`1b7fcd98c402c78cf42082807c73bda9646d360d0608d757858ccf0c77f87d48`.
Raw rounds, source/binary manifests and gate observations are in
`_scratch/performance-followup-20261013/final-20261014/`.

### Original certification correction (`a2ddd7a`)

The zero-tolerance investigation exposed a pre-existing stopping-contract
defect: the inexpensive row/scaling estimate can round below tolerance while
the full reported two-marginal residual remains above it. The solver now
certifies a candidate stop using that full residual and resumes iteration if
certification fails. The final `converged` flag is true exactly when the finite
reported residual is at most the requested tolerance. This applies to standard
and symmetric scaling, dense scaling, and its log-domain fallback. An already
feasible initial iterate can converge with a zero iteration budget.

The warm-started inner solve used by Gromov–Wasserstein certifies the actual
materialized plan, whose multiplication order differs from the public solver's
kernel statistics. A new 8×2 regression reproduced a premature stop at sweep
160 with `tol = 1e-16`; failed materialized-plan certification now continues
within the budget. No tolerance, relaxation safeguard, or power-evaluation
band was changed. The bounded-power optimization remains enabled.

Tests were added before the fix. The native contract sweep initially found
98 failures, the wrapper regression failed, and the expanded warm-plan test
failed before its continuation fix. All now pass. The original experimental
16th rectangular discrepancy now returns `converged = false` after all 2,000
sweeps, with its positive reported residual `2.5673907444456745e-16`.

The new 1,104-case WASM sweep checks the authoritative-residual contract and
budget continuation instead of requiring agreement with the old status bug.
It found zero violations. Compared with main, 22 formerly true flags become
false: 20 at zero tolerance and two dense cases at `1e-13`. Four positive-
tolerance cases change iteration counts. Maximum differences are cost
`1.20e-14`, potentials `5.87e-14`, plan entries `5.92e-14`, and reported residual
`4.44e-14`. These are intentional convergence semantics corrections, not
bitwise compatibility. All 150 native release tests, 110 package tests, and
49 freshly regenerated Python-oracle comparisons pass; formatting and clippy
also pass. The native contract sweep includes 864 combinations. The coverage
run reports 6,854/6,855 measured lines (99.99%), all 549 functions, and 99.79%
regions, so the strict 100% line gate **does not pass**. This persists in a
fresh target, despite no uncovered source line in the missing-line/LCOV
exports; LLVM reports six functions with mismatched data. This is an unresolved
coverage-report limitation, not grounds to lower the gate or claim 100%.
These were the checks on the original certification commit; the later quiet
measurements and passing test-only coverage correction are recorded above.

`tol = 0` means an evaluated floating-point zero, not proof of feasibility in
real arithmetic. The full kernel residual is authoritative for the public
balanced result; reconstructing a plan from exported potentials can still
round differently at high cost/regularization ratios. That existing effect
reaches `8.58e-10` in the offset/fallback sweep in both baseline and candidate.
The internal warm-plan certificate uses the plan it actually returns.

Follow-up artifacts use the `certified-` prefix: native and package logs,
fresh-oracle log, clippy log, broad accuracy results, before-fix regressions,
and the isolated `certified/` package snapshot. The old status-equality failure
below describes the earlier experiment only; it is superseded by the new
residual-contract gate, without changing or erasing the original evidence.

## Exact cleanup (`0b1fe4f`)

The log-domain fallback's weight logarithms are initialized lazily. Normal
kernel scaling therefore avoids two allocations and `n + m` logarithms.
Relative scaling changes are no longer calculated at the final epsilon
level, where only marginal error determines stopping; coarse levels keep
that diagnostic and their original stopping rule.

A 270-case WASM comparison against a freshly rebuilt baseline matched every
output bit, including potentials, dense plans, iteration counts, and status.
It covers rectangular dimensions, zero weights, log/dense methods, zero/one/
full iteration budgets, and small regularization with fallback paths.
The measured 8×8 gain was only about 1%; larger timings were within noise.
This cleanup does not establish that the remaining Julia gap is closed.

## Experimental bounded-power evaluation — not a default integration recommendation

**One `tol = 0` case changes its convergence status.** In the 1,104-case
comparison, the baseline exhausted 2,000 sweeps with `converged = false`
(reported marginal error `1.8735013540549517e-16`). The experiment stopped
at sweep 282 with `converged = true` (reported marginal error
`2.5673907444456745e-16`). Its in-loop marginal criterion rounded to zero.
The existing solver reports whether the in-loop stopping rule fired; its
separately recomputed marginal error can differ by rounding. The experiment
does not change that policy, but it changes arithmetic and cannot claim
bitwise or universal status equivalence. Do not silently include this commit
in a release or cherry-pick it as an exact optimization.

The expensive remaining work at 8×8 is the solver itself, not plan transfer:
41 iterations take about 18 microseconds, while the already packed plan call
is about 0.7 microseconds. Near the fixed point each relaxed update computes
`r^(-omega)` as `exp(-omega * ln(r))`, for `r = scaling * row_sum`.

For `|r - 1| <= 0.001` and `1 < omega <= 1.9`, the experiment evaluates the
fifth-degree binomial instead. Its truncation remainder is below `7.1e-18`;
this bound excludes floating-point evaluation rounding. A 5,000-point
independent 70-digit Decimal comparison found maximum error 0.521 ulp in
the power evaluation. The existing log/exp implementation remains in use
outside that band and the `omega = 1` step is unchanged. The band lies inside
the existing dual-ascent safeguard's analytic acceptance region. The code
has no size-specific dispatch, cached results, or changed tolerance.

### Numerical evidence

- All 147 native release tests passed, including existing solver, property,
  reference-oracle, zero-weight, underflow, absorption, convergence, and
  over-relaxation checks; one new test covers high-precision power fixtures
  and exact preservation of the old path outside the band.
- All 109 package tests passed. Fresh POT/SciPy/GUDHI/networkx reference
  regeneration and all 49 resulting WASM oracle comparisons passed using the
  existing environment; committed fixtures were not changed.
- `cargo clippy --workspace --all-targets -- -D warnings` and formatting passed.
  The existing native coverage gate passed: 6,737/6,737 measured lines and all
  544 measured functions executed (wasm-bindgen wrappers excluded as in CI).
  Region coverage was 99.75%; this is not a claim of exhaustive input coverage.
- The 1,104 WASM comparisons cover log/dense methods, symmetric and rectangular
  inputs, zero weights, epsilon schedules, absorption/fallback, zero/one/full
  budgets, and tolerances `0`, `1e-13`, and `1e-9`.
- All 744 positive-tolerance cases retained their status and iteration count.
  The sole changed status/iteration result was the zero-tolerance case above.
- Maximum baseline/experiment differences: cost `8.89e-16`, potentials
  `1.34e-15`, returned plan entries `5.92e-14`, and reported marginal error
  `8.37e-16`.
- Independently summing returned plan costs and both marginals passed a
  roundoff bound scaled by potential/cost magnitude divided by regularization.
  High-offset fallback cases in both versions expose cancellation when a plan
  is reconstructed from potentials; the largest reported-versus-reconstructed
  marginal difference was `8.58e-10`. No solver tolerance was relaxed.

### Local timing evidence

Fresh baseline and candidate builds used Rust 1.98.1, Binaryen 123, and
Node 24.4.0 on Apple M2 Ultra. Calls include the public API boundary and dense
plan materialization. Inputs are the existing cross-language benchmark
matrices; regularization is 0.05, tolerance is `1e-9`, and maximum sweeps are
100,000. Paired trials use 11 alternating rounds after warmup.

| Matrix | Baseline solve + plan | Experiment | Speedup | Iterations in both |
| --- | ---: | ---: | ---: | ---: |
| 8×8 | 18.734 µs | 11.976 µs | 1.564× | 41 |
| 128×128 | 513.437 µs | 420.904 µs | 1.220× | 34 |
| 2048×2048 | 90.239 ms | 90.643 ms | 0.996× | 29 |

A separate fresh nine-round alternating comparison with Julia's existing
OptimalTransport adapter measured **11.897 µs** for the experimental public
WASM solve + plan and **16.749 µs** for Julia, a **1.408×** advantage on 8×8.
Cost agreement and both adapters' marginal checks passed. This is evidence
for the experimental branch, not a claim about main or the prepared release.

**All timings remain provisional:** the host load average was about 12.8–13.6,
above the existing quiet-run threshold of 6. No unrelated workload was stopped.
The small cleanup-only changes are indistinguishable from noise; the larger
8×8 and 128×128 experimental gains warrant a quiet rerun but do not remove the
zero-tolerance semantic caveat. No GPU implementation was changed.

## Reproduction artifacts

The workspace evidence directory is `_scratch/sinkhorn-perf-20261013/`:

- `baseline/`, `lazy/`, `exact/`, `experimental/`: built comparison packages.
- `compare.mjs`, `lazy-comparison.json`, `exact-comparison.json`: exact cleanup
  comparisons, including raw rounds and host load.
- `power-oracle.py`, `power-oracle.json`: 70-digit scalar calculation.
- `accuracy.mjs`, `power-accuracy.json`: general WASM comparison, including the
  intentionally failing status-equality gate and the complete discrepant case.
- `power-compare.mjs`, `power-comparison.json`: paired timing rounds.
- `compare_external.py`, `power-external-comparison.json`: current Julia run.
- `power-tests.log`, `power-build.log`: native tests and optimized WASM build.
- `package-tests.log`, `fresh-oracles.log`, `clippy.log`, `coverage.log`:
  final correctness checks. `manifest.json` records source and binary hashes.

The accuracy sweep deliberately exits nonzero for the zero-tolerance status
change; a successful native test suite must not be used to conceal this gate.
