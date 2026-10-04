# Changelog

## Unreleased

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
