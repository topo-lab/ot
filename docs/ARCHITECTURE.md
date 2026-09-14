# Architecture

```
ot-wasm/
├── Cargo.toml                  # cargo workspace (Rust 1.98 stable, wasm32-unknown-unknown)
├── crates/
│   ├── ot-core/                # pure Rust solvers, zero runtime deps, f64
│   │   ├── src/cost.rs         # pairwise cost matrices
│   │   ├── src/sinkhorn.rs     # log-domain Sinkhorn, ε-scaling, dense fallback, symmetric fixed point, S_ε
│   │   ├── src/emd.rs          # exact OT: primal network simplex, block pivoting
│   │   ├── src/one_d.rs        # 1-D closed form (quantile merge), sliced Wasserstein
│   │   ├── src/unbalanced.rs   # KL-unbalanced Sinkhorn
│   │   ├── src/barycenter.rs   # fixed-support IBP barycenters, Janati debiasing
│   │   ├── src/gromov.rs       # entropic Gromov–Wasserstein (experimental)
│   │   ├── tests/oracle.rs     # POT fixture comparisons
│   │   └── benches/solvers.rs  # criterion
│   └── ot-wasm/                # wasm-bindgen surface (flat Float64Array in/out)
├── packages/ot-wasm/           # npm package
│   ├── pkg/                    # wasm-bindgen output (built, gitignored)
│   ├── src/index.ts            # typed public API over pkg/
│   ├── gpu/sinkhorn.wgsl       # WebGPU kernel: tiled online log-sum-exp, on-the-fly cost
│   ├── gpu/sinkhorn.ts         # GPU driver (buffers, ε schedule, readbacks)
│   └── test/                   # node smoke tests + headless-Chrome GPU parity
├── scripts/
│   ├── build_wasm.sh           # cargo → wasm-bindgen → wasm-opt
│   └── gen_fixtures.py         # POT oracle fixtures → test/fixtures/*.json
├── test/fixtures/              # oracle JSON (committed)
├── benchmarks/                 # recorded numbers
└── docs/                       # research memos, ADRs, team, roadmap
```

## Data flow

1. Caller supplies flat `Float64Array` points/weights/costs.
2. CPU path: `src/index.ts` → wasm-bindgen → `ot-core` (f64). Results come back as
   fresh `Float64Array`s; there are no handles to free in the public API
   (the wrapper frees wasm-bindgen structs in `finally`).
3. GPU path: `GpuSinkhorn.solve` uploads points (padded to `vec4<f32>`), log
   weights and zeroed potentials; runs the ε schedule with `k` sweeps per
   submit; reads back an n-vector of per-row residuals every `checkEvery`
   sweeps; a final `row_cost` dispatch yields `⟨P, C⟩` and mass. No n×m
   buffer exists at any point.

## Invariants

- `ot-core` has `#![forbid(unsafe_code)]`, no dependencies, and never panics
  on user input: every solver validates and returns `OtError`.
- Solvers are deterministic given inputs (no RNG; sliced directions are
  supplied by the caller, `randomDirections` in TS is a seeded generator).
- The exact solver's output is certified in tests by LP duality
  (`emd::tests::certify`): primal feasible, dual feasible, zero gap.
- The GPU kernel is validated against the f64 CPU solver on every CI run
  with a GPU (see `benchmarks/gpu_parity_*.md` for the expected agreement).

## Precision

CPU is f64 throughout. GPU is f32: with coordinates scaled to O(1) the
usable floor is `ε / max C ≳ 1e-4`; below that, or when a sparse plan is
required, use `emd` on the CPU. WGSL has no `−inf`: `−1e30` stands in for
log of a zero weight and all `exp` arguments are clamped.

## Relationship to tda-wasm

`tda-wasm` (C++/Emscripten, GUDHI + Geogram + Hera) and `ot-wasm` (Rust) are
separate wasm modules with separate linear memories. They exchange flat
typed arrays by copy. Persistence-diagram OT (M3) will take Hera's output
as arrays; semi-discrete OT (M2) will take Geogram regular-triangulation
output as arrays. Neither module links the other.
