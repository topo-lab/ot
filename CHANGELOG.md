# Changelog

## Unreleased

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
