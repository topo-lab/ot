# Data-only OT harvest

This directory contains independently written observation, conversion and
analysis scripts. Upstream source checkouts and the Python environment are
ignored. No upstream implementation or test comments are committed.

The regression corpus lives in
`packages/ot-wasm/test/fixtures/upstream/{pot,scipy,lemon,ott}`.
Each manifest identifies every source origin, installed version, source commit,
license, conversion, reference controls and tolerance. Identical numeric inputs
are deduplicated, but their observed test names are retained.

## Sources and scope

- POT 0.9.6.post1: `test/test_ot.py`, `test/test_1d_solver.py`,
  `test/test_bregman.py`, `test/test_sliced.py`,
  `test/unbalanced/test_sinkhorn.py`, `test/gromov/test_bregman.py`;
  API doc examples and synthetic example scripts. The initial selected pytest
  run passes; see `capture_status.json`. A second unbalanced run records the
  KL-reference convention and common/infinite marginal penalties.
- SciPy 1.15.3: Wasserstein tests and three API examples, validation inputs,
  shared assignment matrices, rectangular variants, transposes and tied costs.
  Rectangular assignments acquire zero-cost dummy nodes and unit masses, so
  the exact assignment objective is preserved.
- LEMON: the pinned `tpet/lemon` source mirror, minimum-cost-flow tables,
  asserted totals and documented supply constraints. Two uncapacitated cases
  reduce exactly to transport by lower-bound shifting and shortest paths.
  Capacitated, empty, infeasible, unbounded and inequality-supply cases remain
  explicit exclusions. LEMON itself is not needed to replay its asserted totals.
- OTT-JAX 0.6.0: concrete realized inputs from its seeded univariate tests and
  grid differentiation tests. The latter contribute primal transport problems,
  not gradient assertions. Tests execute with JAX x64 and `key(0)`. `SqPNorm`
  and `PNormP` divide their costs by 2 and p, respectively; that scale is
  explicitly undone when comparing to `W_p^p`. Raw upstream costs and plans
  are retained too. Grid plans are materialized from the recorded grid dual
  potentials using OTT's dense geometry with identical Cartesian costs.

The `*-inventory.json` files enumerate test functions and paths of repository
tests, examples, notebooks, documentation and bundled data. They are discovery
inventories, not assertions that all listed sources have been converted.
The SciPy inventory intentionally includes surrounding non-OT tests.
No third-party bundled dataset is redistributed. Numeric synthetic arrays and
LEMON's licensed network tables are the only data harvested.

This is a substantial finite harvest, not an exhaustive conversion of those
repositories. Manifests retain `not converted` cases separately from genuine
`out of scope` features, including size-limited/batched candidates and published
numbers not reconstructed. Unselected backend/device/autodiff tests, additional
notebooks and paper tables remain future work. Do not infer unsupported API
features from a deferred case or claim the inventories are complete test coverage.

`doc_status.json` records two doctest failures and an ImportError in the
quickstart script. They are not reported as passing upstream checks. Six other
synthetic example scripts completed. Numeric references are independently
recorded from installed packages, rather than taken from a failing doctest's
printed representation.

## Reproduction

Run from the repository root. Check out the commits listed in the manifests
under this directory's ignored `sources/{pot,scipy,lemon,ott}` directories.
Use Python 3.13 with NumPy 2.1.3, SciPy 1.15.3 and POT 0.9.6.post1.
For OTT, use a research-local venv with OTT-JAX 0.6.0 and JAX/jaxlib 0.11.2.
There are no Python dependencies at npm test time.

```sh
R=research/rust-port-2026-10/37-upstream-tests/droid-ot
python3 "$R/capture_pot.py" \
  test/test_ot.py test/test_1d_solver.py test/test_bregman.py test/test_sliced.py \
  test/unbalanced/test_sinkhorn.py test/gromov/test_bregman.py \
  -k 'not device and not gradient and not warmstart and not empirical and not lazy and not geomloss and not screenkhorn and not unmix and not bary_2d and not convolutional and not multi and not log_multib and not max_sliced and not sphere and not unif_circle and not fgw and not barycenter_gromov and not barycenter_fused and not stochastic'
python3 "$R/recapture_unbalanced.py"
python3 "$R/harvest.py"
"$R/.venv/bin/python" "$R/harvest_ott.py"
node "$R/compare.mjs"
python3 "$R/analyse.py"
python3 "$R/finalize.py"
node scripts/run_test_files.mjs 'packages/ot-wasm/test/upstream_*.test.mjs'
npm test --prefix packages/ot-wasm
```

Generation resets known-disagreement snapshots to upstream-only outputs before
comparison. Finalization refuses any new, unanalysed mismatch. The four pinned
POT failures retain both full outputs and independent mathematical diagnostics.
Exact feasibility diagnostics use rational arithmetic on the represented binary64
values. Debiased first-order diagnostics are numerical necessary conditions,
not global-optimality certificates. Engine code must not be changed to fit them.

The initially copied build artifacts were stale and failed TypeScript checking.
A fresh wasm/TypeScript build fixed the artifact mismatch without source changes.
An early test invocation before fixture manifests existed failed; subsequent
fixture tests and the final gate are the validation evidence.
