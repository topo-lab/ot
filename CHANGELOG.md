# Changelog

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
