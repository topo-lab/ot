# Changelog

## Unreleased

Second speed pass (2026-10-05), against the Python counterparts measured by
`benchmarks/python_comparison` (matched accuracy, single-threaded Python; see
its `RESULTS.md`): ot-wasm is now faster in 89 of 92 pairings (was 69 of 84);
the three others are `GpuMatmul` against Apple's MPS through torch. Backward compatibility was not kept: defaults, iteration
paths, one wasm method code and one random stream change, as listed. MSRV
stays 1.85; wasm 230 KB (was 198 KB).

- **Over-relaxed scaling** (ADR-009, new module `relax`): balanced Sinkhorn
  (`Method::Log`), KL-unbalanced Sinkhorn and IBP barycenters take
  `x ← x + ω (x* − x)` steps in log-scalings (Thibault et al. 2021) with a
  per-coordinate dual-ascent safeguard and ω estimated from the observed
  convergence rate (Young's SOR relation, capped at 1.9). Same fixed points
  and stopping rules (the balanced test now adds the column error of the
  iterate, which over-relaxation makes nonzero). Sweeps on the comparison
  inputs (tol 1e-6): Sinkhorn n = 1024–2048 at ε = 0.01 191–192 → 39–45, at
  ε = 0.05 49–51 → 20–21; unbalanced (ε = 0.05, ρ = 1) 126 → 34–40.
  **new** options `SinkhornOptions::overrelaxation`,
  `UnbalancedOptions::overrelaxation`, `BarycenterOptions::overrelaxation`
  (default `true`); TypeScript `sinkhorn(…, { overrelaxation: false })` and
  wasm `sinkhorn_solve` method code 2 run plain sweeps.
- **ε-scaling** is skipped by the over-relaxed solvers when
  `max C − min C ≤ 1500 ε` (relaxed sweeps from zero are faster there); it
  still runs below that ε (ADR-007 amended).
- **Barycenter** (ADR-010): plain IBP runs on stabilised kernels (one shared
  `exp(−C/ε)` until a problem needs absorption, per-problem kernels after it,
  log-domain iteration when a kernel row or column vanishes), over-relaxed;
  103–116 → 39–40 iterations on the comparison inputs (n = 256–512, k = 4,
  ε = 0.002). The log-domain form remains for `debiased = true` and as the
  fallback.
- **Gromov–Wasserstein** (ADR-011): gradient products in f32 until the plan
  moves by less than 1e-7 per outer step, then f64; **new**
  `GromovOptions::mixed_precision` (default `true`). Outer iterations
  unchanged on the comparison inputs; plans within 2.3e-9 (L1) of the all-f64
  run. The register tiles are now 2×16 (f64 24.6, f32 44 GFLOP/s in wasm).
- `pairwiseCost`: rows vectorised over columns (y in structure-of-arrays
  form, one pass for d ≤ 3); bit-identical values.
- `sinkhornPlan` (wasm) uses the vectorised `exp` of `fastmath` (≤ 0.96 ulp;
  it called the platform `exp`); **new** `ot_core::sinkhorn::plan_from_potentials`,
  which `SinkhornResult::plan` now uses.
- **`randomDirections` (TypeScript): the stream for a given seed changed.**
  xoshiro128** (Blackman & Vigna) seeded by splitmix32 replaces the BigInt
  xorshift64; d = 2 normalises uniform disc points, d = 3 uses Marsaglia's
  1972 map from the disc to the sphere, d ≥ 4 normalises polar-method normals,
  d = 1 gives ±1; the seed is taken modulo 2³². 100 000 directions in 3-D:
  69 → 0.8 ms.
- `GpuMatmul`: device buffers are kept between calls (**new** `release()`),
  `Float32Array` inputs are uploaded without conversion, calls run one at a
  time. A 128×128-tile kernel with 8×8 outputs per thread and vec4 shared
  memory was 5–10× slower than the 64×64 kernel on M2 Ultra (n = 256–2048,
  device-resident buffers) and was dropped.
- **Fix (exactness of `diagramWasserstein`, from the tda-wasm port of
  d7a97ba).** The simplex's pricing tolerance was `1e-12 · max C` over every
  arc, pruned far pairs included: one pair 10⁶ apart costs 10¹⁸ at `q = 3`, no
  improving arc entered, and the all-to-the-diagonal start came back
  (`W_3 = 1.562` for a true 1.005). And improvements below that tolerance
  were left: `W_3(X, X)` of the fixture's noisy n = 300 diagram was 1.4e-4.
  Now the tolerance follows the largest priced cost, and an exact final
  pricing phase (potentials recomputed from the tree, any arc negative beyond
  the rounding of its reduced cost) runs after the main phase. Plain `emd`
  had the second defect too (one far pair: up to 2 % above the optimum on
  n = 200 instances) and gets the same final phase. A diagonal cost or an
  essential gap that overflows at order `q` is refused with
  `OtError::InvalidCost`. Tests: `W_q(X, X) = 0` on every fixture diagram for
  q ∈ {1, 2, 3, 5}, p ∈ {1, 2, ∞}; a far outlier added to every GUDHI + POT
  fixture case; brute force with far outliers; the plain-emd decomposition.
- **Fix (`emd::verify` and TypeScript `emdVerify` certified suboptimal
  plans).** Their cost and duality conditions allowed `tol · max(1, max |C|)`:
  one far pair (`|C| = 10¹⁸`, a cost no plan uses) widened them to 10⁹, and
  v0.1.1's plans on the far-pair inputs above, 0.19–1.9 % over the optimum
  with `u = v = 0`, passed at tol 1e-9. The tolerances now follow the costs
  plans move. With `b' = b · Σa/Σb`, the plan's marginals `r` and `c`,
  `R = C − u − v` (evaluated with error-free sums), `S = Σ P_ij |C_ij|`,
  `G = Σ P_ij |R_ij|` and `V = Σ min(r_i, c_j) · max(0, −R_ij − tol · |C_ij|)`,
  a result is accepted if and only if the shapes match, `C`, `u` and `v` are
  finite, `|r_i − a_i| < tol`, `|c_j − b'_j| < tol`, `P ≥ 0`,
  `|⟨P, C⟩ − cost| ≤ tol · S` and `G + V ≤ tol · S`; then
  `⟨P, C⟩ ≤ ⟨Q, C⟩ + tol · (S + ⟨Q, |C|⟩)` for every plan `Q` with the
  marginals of `P`. Also: dual constraints on arcs that no such plan can use
  (a zero-mass row or column) no longer count; NaN potentials, which passed,
  are refused; potentials so much larger than the costs that their rounding
  exceeds `tol · S` are refused even when the plan is optimal. Tests first:
  new fixture `emd_far_pair.json` (the eight v0.1.1 plans, now rejected, and
  the e310372 optima, accepted) in Rust and Node, and unit tests for each
  condition. The Rust fixture loader parses floats exactly (`serde_json`
  feature `float_roundtrip`; the default parser can be one ulp off).
- Harness: POT's default `ot.sinkhorn` (Sinkhorn–Knopp) added to the
  comparison; the GPU matrix product gets float32 host arrays, as the torch
  rows do.

Performance branch (2026-10-04). Public API and result shapes unchanged
except for the additions marked **new**; MSRV stays 1.85.

- Sinkhorn (`Method::Log`, the default): stabilised kernel scaling with
  absorption (Schmitzer 2019) replaces the log-domain sweeps, which remain
  as the fallback when a kernel row or column vanishes. The row-marginal
  error is read off every sweep, so `check_every` now applies only to
  `Method::Dense`. Coarse ε levels are warm starts (stop at a marginal
  error of 1e-3 of the mass) and halving ε reuses the kernel without
  exponentials. Same fixed points; results move within `tol`; iteration
  counts drop (n = 2048, ε = 0.05: 139 → 47 sweeps). On the comparison
  inputs (n = 1024–2048, ε = 0.01–0.05, tol 1e-6): 72–105× faster in wasm,
  31–46× natively; Sinkhorn divergence 111× in wasm.
- Symmetric fixed point (divergence terms), KL-unbalanced Sinkhorn and the
  inner solves of Gromov–Wasserstein run on the same kernel; unbalanced
  coarse levels stop once the potentials move by less than ε/10 per sweep
  (n = 1024, ε = 0.05, ρ = 1: 250 → 127 sweeps, 86× faster in wasm).
- `UnbalancedOptions::reg_m = ∞` is balanced Sinkhorn (it used to produce
  NaN); `symmetric_sinkhorn` and `sinkhorn_unbalanced` reject a non-finite
  `reg`, and `symmetric_sinkhorn` rejects an ε-scaling ratio outside (0, 1)
  instead of looping.
- Vectorisable `exp` (≤ 0.96 ulp) and fixed-lane reductions in the
  log-domain loops, the dense method and the IBP barycenter (3.0× in wasm,
  same iterations). No `algebraic_*` float ops: the summation order is
  fixed in the source, so these give the same bits natively and in wasm.
- Exact EMD: block pricing over contiguous row segments with a vectorised
  min; identical pivots and plans, 2.0–2.5× faster.
- Gromov–Wasserstein: register-tiled matrix products (bit-identical to the
  naive loops, 2.2× in wasm) and warm-started inner solves; n = 256 runs in
  0.54 s in wasm (was 10.3 s), same outer iterations.
- **new** `ot_core::persistence::{wasserstein, bottleneck}` and the wasm /
  TypeScript `persistence_wasserstein` / `persistence_bottleneck`,
  `diagramWasserstein` / `diagramBottleneck`: exact `W_q` (ground metric
  `L_p`) and exact bottleneck distance between persistence diagrams, with an
  optimal matching; essential points matched by kind (GUDHI/Hera
  convention). **new** error variant `OtError::InvalidDiagram`.
- WebGPU: the half-step kernel gives each row 64 threads and a
  workgroup-memory reduction (no subgroups, Safari-compatible), one compute
  pass per submit; **new** option `levelSweeps` (default 5, was a fixed 20
  sweeps per coarse ε level). 3.9–8.9× faster at n = 2048–8192.
- **new, experimental** `GpuMatmul` (gpu/matmul.wgsl): tiled f32 matrix
  product on WebGPU, the building block for GW's gradient `D₁·P·D₂ᵀ`
  (parity with the f64 product ≤ 1e-6 relative in `test:gpu`; the 256-point
  chain takes 1.5 ms against 3.4 ms on CPU wasm). Not wired into GW: with
  f32 products the outer residual stalls near 2e-8, above GW's default
  tolerance 1e-9 (a hybrid run at tol 1e-7: 347 ms, gw within 4.7e-6).
- All sorts in `ot-core` share one unstable (key, index) sort with index
  tie-break (same order as before); wasm 198 KB.
- Tests and tooling: GUDHI/Hera/brute-force persistence fixtures, a
  persistence proptest with metric axioms, `npm run bench:gpu`.

- Tests: property-based suite (proptest), validation suite for every error
  path, second oracle (SciPy LAPJV and HiGHS LP), 1-D Gaussian closed form,
  zero-weight Sinkhorn fixtures, native tests of the binding logic and
  wasm-bindgen wrapper tests run as real wasm in Node, Node fixture runner over
  all oracles, extended WebGPU parity (unbalanced, d = 1…4, over-relaxation,
  error paths). Rust line coverage 100%, gated in CI.
- `emd::verify` (and `emdVerify` in TypeScript): public LP-duality certificate;
  now also checks that the reported cost equals `⟨P, C⟩`.
- `sinkhorn` routes symmetric problems (`a = b`, `C = Cᵀ`) to the averaged
  fixed point; the alternating scheme stalls on nearly decoupled inputs.
- WebGPU: unbalanced runs stop on the fixed-point residual `max|Δf|/ε`.
- Debiased barycenter marked experimental: the fixed-point iteration drifts
  for large ε (also in POT); no external oracle.

## 0.1.0 (2026-09-14)

First milestone. Original Rust core, wasm bindings, WebGPU Sinkhorn.

- `ot-core`: pairwise costs; log-domain Sinkhorn with ε-scaling, dense fallback,
  symmetric fixed point and Sinkhorn divergence; exact OT by primal network
  simplex (block pivoting, LP-duality certified); 1-D closed form and sliced
  Wasserstein; KL-unbalanced Sinkhorn; fixed-support IBP barycenters (stable)
  with Janati debiasing marked **experimental**; entropic Gromov–Wasserstein
  (experimental; POT oracle ~1e-4 relative, not 1e-7).
- `ot-wasm` (Rust) + `packages/ot-wasm` (TypeScript): flat typed-array API,
  errors as JS `Error`.
- WebGPU: `gpu/sinkhorn.wgsl` tiled online log-sum-exp with on-the-fly
  squared-Euclidean cost, O(n+m) memory, unbalanced damping and
  over-relaxation knobs; headless-Chrome parity test.
- Oracles: POT 0.9.6 fixtures for every solver (`scripts/gen_fixtures.py`).
- Docs: library/licence survey, algorithm memo, ADRs, team roster, roadmap.
