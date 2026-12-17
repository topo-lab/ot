# Architecture

```
ot-wasm/
├── Cargo.toml                  # cargo workspace (Rust 1.98 stable, wasm32-unknown-unknown)
├── crates/
│   ├── ot-core/                # pure Rust solvers, f64; no runtime dependency but musl-math
│   │   ├── src/cost.rs         # pairwise cost matrices
│   │   ├── src/sinkhorn.rs     # Sinkhorn: stabilised kernel scaling (default, over-relaxed), log-domain fallback, Sinkhorn–Knopp method, ε-scaling, symmetric fixed point, S_ε, plan from potentials
│   │   ├── src/kernel.rs       # stabilised kernel K̂ = exp((f̂+ĝ−C)/ε): build, exp-free ε halving, fused row/column pass, absorption, ε schedule
│   │   ├── src/relax.rs        # over-relaxed scaling steps: dual-ascent safeguard, adaptive ω (Young's relation)
│   │   ├── src/fastmath.rs     # vectorisable exp, fixed-lane reductions (no algebraic_*, MSRV 1.86)
│   │   ├── src/linalg.rs       # register-tiled matrix products, f64 and f32 (bit-identical to the naive loops); public matmul_f32 for GpuMatmul
│   │   ├── src/emd.rs          # exact OT: primal network simplex from a greedy feasible forest, integer masses, block pivoting over vectorised row segments, pivots only when the cycle sum proves a negative reduced cost (the pivot's tree update derived from LEMON, see THIRD_PARTY_LICENSES.md); plans as non-zero entries (`emd_sparse`); `EmdSolver` keeps buffers between solves
│   │   ├── src/emd/assignment.rs # square equal-mass problems (n ≤ 512) first: Jonker–Volgenant shortest augmenting paths (wasm SIMD kernels with scalar twins), kept only with an exact LP certificate (reduced-cost check on every arc, exact sign tests)
│   │   ├── src/persistence.rs  # persistence diagrams: exact W_q (diagonal-augmented simplex; powers from musl_math::pow) and bottleneck (k-d tree matching)
│   │   ├── src/one_d.rs        # 1-D closed form (quantile merge), sliced Wasserstein
│   │   ├── src/unbalanced.rs   # KL-unbalanced Sinkhorn on the stabilised kernel
│   │   ├── src/barycenter.rs   # fixed-support IBP barycenters on stabilised kernels (log-domain fallback), Janati debiasing
│   │   ├── src/gromov.rs       # entropic Gromov–Wasserstein (experimental; f32 products early, then an f64 product updated by f32 products of the plan's change, f64 to close)
│   │   ├── tests/oracle.rs     # POT / SciPy / GUDHI / Hera fixture comparisons
│   │   ├── tests/*validation.rs, transport_regressions.rs # error paths, audit fixes, stopping criteria, initial plans
│   │   └── benches/solvers.rs  # criterion
│   ├── musl-math/              # musl's exp, log, pow, hypot in Rust, bit for bit (copy of @topolab/tda's rust/musl-math; UPSTREAM.json, scripts/sync-musl-math.mjs)
│   ├── musl-math-oracle/       # musl's recorded results (5.2M random cases + edges), checked natively (tests/oracle.rs) and on wasm32 (ot-wasm/tests/musl_math.rs); not linked into the .wasm
│   ├── memory-phase/           # the wasm module's phase record, checked capacity macros and capacity-overflow panic hook (copy of @topolab/tda's rust/memory-phase; UPSTREAM.json, scripts/sync-memory-phase.mjs)
│   └── ot-wasm/                # wasm-bindgen surface (flat Float64Array in/out), private to the npm package; errors carry the TypeScript parameter names (api::Names)
├── packages/ot-wasm/           # npm package @topolab/ot: entry points `.`, `./experimental`, `./ot.wasm`, `./package.json`
│   ├── pkg/                    # wasm-bindgen output (built, gitignored; not exported except the binary, as ./ot.wasm)
│   ├── src/index.ts            # the public API over pkg/: plain functions after load(), plain-data results
│   ├── src/experimental.ts     # @topolab/ot/experimental: GpuMatmul, GpuMatrix (may change or go away)
│   ├── src/load.ts             # load / unload / isLoaded: one instance per module graph, shared with GpuMatmul
│   ├── src/check.ts            # argument checks: TypeError for a wrong type, RangeError out of range, naming the parameter
│   ├── src/dispose_keys.ts     # the keys `using` reads (Symbol.dispose, Symbol.for("Symbol.dispose"))
│   ├── gpu/sinkhorn.wgsl       # WebGPU kernel: 64 threads per row, online log-sum-exp, workgroup reduction, on-the-fly cost
│   ├── gpu/sinkhorn.ts         # GPU driver (buffers, ε schedule, readbacks)
│   ├── gpu/matmul.wgsl         # f32 GEMM: 32×64 tile per 64 threads, 4×8 per thread, vec4
│   ├── gpu/matmul.ts           # GpuMatmul: wasm below the GPU round trip, staged uploads, resident GpuMatrix
│   ├── scripts/link_pkg.mjs    # dist/pkg/ re-exports ../../pkg/ot_wasm.js, so the package ships the wasm once (in pkg/)
│   ├── README.md               # the manual of the TypeScript package (the repo-root README.md is the repository's front page); its js examples are run as written
│   ├── README.npm.md           # the short README of the npm page: the published archive's README.md (scripts/prepare-publication.mjs, which leaves docs/*.md out of the archive)
│   ├── scripts/check_package_docs.mjs # LICENSE, THIRD_PARTY_LICENSES.md, CHANGELOG.md, docs/NUMERICAL_CONTRACTS.md, docs/FIT_ESTIMATES.md: byte-identical copies of the repo-root files (npm test fails on drift; npm run sync:docs)
│   └── test/                   # node smoke/fixture/validation tests + headless-Chrome GPU parity (with the safety result) and bench pages
├── scripts/
│   ├── build_wasm.sh           # cargo (local path prefixes remapped) → wasm-bindgen (result copies rewritten to the Float64Array copy constructor; `__ot_unload` added for unload()) → wasm-opt (metadata sections stripped) → every f64x2.extract_lane rewritten through i64x2 (f64_lane_reads.mjs; Rosetta for Linux) → path check, staged so pkg/ is replaced whole
│   ├── check_wasm_paths.mjs    # fails if a built file names a local path (home, temp, cargo or rustup directories)
│   ├── f64_lane_reads.mjs      # rewrites each f64x2.extract_lane into i64x2.extract_lane + f64.reinterpret_i64 (copy of @topolab/tda's; f64_lane_reads.UPSTREAM.json, sync-f64-lane-reads.mjs)
│   ├── rosetta_check.sh        # on demand: the lane-read probe and the npm suite in a linux/amd64 Docker container (Rosetta for Linux on Apple silicon)
│   ├── gen_fixtures.py         # POT / SciPy / GUDHI oracle fixtures → test/fixtures/*.json (or --out-dir)
│   ├── gen_exact_fixtures.py   # exact optima (integer min-cost flow) → test/fixtures/emd_exact.json (or --out)
│   ├── generate_experimental_oracles.py # POT debiased barycenters and GW plans with shared starts → test/fixtures/experimental.json
│   ├── check_python_oracles.py # regenerates every Python oracle in a temporary directory and runs the Node comparisons on it
│   └── requirements-oracles.txt # pinned oracle versions
├── test/fixtures/              # oracle JSON (committed)
├── benchmarks/                 # recorded numbers; python_comparison/ (vs Python libraries), gpu_matmul/ (GEMM kernels)
└── docs/                       # numerical contracts, fit estimates, references
```

## Data flow

1. Caller supplies weights and matrices as `Float64Array`s (or arrays of
   numbers) and point clouds as `{ coords: Float64Array, d }`, after one
   `load()`.
2. CPU path: `src/index.ts` → wasm-bindgen → `ot-core` (f64). The wrapper
   checks types (`TypeError`) and integer controls (safe integers within
   u32, `RangeError`) before they reach a `usize` parameter, which would
   truncate or wrap them. Every export returns plain numbers or one flat
   `Float64Array` (no wasm-bindgen classes, so no handles to free);
   multi-part results are packed (`sinkhorn_solve`: `[cost, dualValue,
   marginalError, iterations, converged, f, g]`; `barycenter_detailed`:
   `[iterations, converged, change, residual, p]`; `gromov_detailed` and
   `sinkhorn_divergence_detailed` likewise lead with their status) and the
   wrapper unpacks them into plain objects. An `OtError` becomes a JS
   `RangeError` (an argument out of range) or `Error` (a failure inside the
   engine) whose text is `OtError::message_with` in the TypeScript API's
   parameter names (each export's `api::Names`) with numbers spelled by an
   imported `String` (JavaScript's spelling), so the wasm links no float
   formatting (about 25 KB). `emd` instead works in a scratch region of
   wasm memory that the module keeps (`emd_reserve`): the wrapper writes
   `a`, `b` and `M` there through a cached `Float64Array` view (rebuilt
   when memory growth detaches it), `emd_run` writes `[cost,
   pivots, k, support, mass, u, v]` after them (the plan's non-zero entries
   only) and returns `k`, `-1` (argument) or `-2` (engine), and the wrapper
   copies the result into one buffer, `[mass | u | v | plan]` then
   `support`, whose views are the result's own properties.
3. GPU path: `GpuSinkhorn.solve` first validates and derives everything on the
   host (`prepare`: integer controls, f32-finite coordinates, squared diameter
   within f32, `reg` a normal f32, equal masses when balanced, an ε schedule
   of at most 1024 levels) so a rejected problem allocates nothing;
   `execute` then registers every buffer it creates and `solve` destroys them
   in a `finally`. It uploads points (padded to `vec4<f32>`), log
   weights and zeroed potentials; runs `levelSweeps` sweeps per coarse ε
   level and checks the target level every `checkEvery` sweeps (one compute
   pass per submit, 64 threads per output row); reads back an n-vector of
   per-row residuals per check; a final `row_cost` dispatch yields `⟨P, C⟩`
   and mass. No n×m buffer exists at any point.
4. Persistence diagrams: flat `[birth, death, …]` arrays in, `[distance,
   i0, j0, …]` out (`-1` = diagonal); the TypeScript wrapper returns
   `{ distance, matching: Int32Array }`.

## Invariants

- `ot-core` has `#![forbid(unsafe_code)]`, no dependency but `musl-math`
  (same workspace, also `forbid(unsafe_code)`), and never panics
  on user input: every solver validates and returns `OtError`, including
  non-finite controls (`reg`, `tol`, exponents), ε schedules over 1024
  levels and costs or kernels that overflow.
- `converged` is reported only when the solver's stopping criterion holds:
  balanced Sinkhorn's reported L1 marginal error at most `tol` (a cheap
  in-loop estimate only triggers that full check), the barycenter's
  histogram change and coupling residual, Gromov–Wasserstein's f64 step
  with a converged inner solve and a feasible plan, all three solves for
  `sinkhornDivergence` (half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018)). `certificate::verify` (behind `emdVerify`)
  fails closed: a non-finite input or tolerance is a violation or an error,
  never a pass.
- Results are plain objects of typed arrays, numbers and booleans, with no
  getters or methods, so `postMessage` and `structuredClone` keep them
  whole (`test/plain_data.test.mjs`). `unload()` resets the wrapper's views
  and scratch address with the instance.
- Solvers are deterministic given inputs (no RNG; sliced directions are
  supplied by the caller). `randomDirections` is a seeded generator
  (`ot-core::directions`, xoshiro128** since 2026-10-05, Rust since
  2026-10-15) whose logarithm is fdlibm's (`ot-core::fdlibm`), so a seed
  gives the same bits on every host and target.
- `diagramWasserstein` computes its powers (the final root at every order,
  the costs at an order other than 1 and 2, the ground metric and the
  diagonal factor at a finite `internalP` other than 1 and 2) with
  `musl_math::pow`, the `pow` of Emscripten 4.0.15's musl, as
  @topolab/tda's copy of `persistence.rs` does, so both packages give
  the same bits on every target (`test/fixtures/diagram_wasserstein_bits.json`). The other `exp`, `ln` and
  `powf` calls of `ot-core` (Sinkhorn, unbalanced, barycenters, Minkowski
  costs, 1-D and sliced `p`) use the platform's libm, so their last bits can
  differ between a native build and the wasm; their fixtures hold them to
  tolerances, not bits.
- TypeScript computes nothing: since 2026-10-15 `randomDirections` and
  `emdVerify` are Rust too, and `packages/ot-wasm/src` only checks arguments
  and moves typed arrays (the WebGPU drivers also build pipelines and
  buffers). The old TypeScript code of both is kept as a test oracle in
  `packages/ot-wasm/test/oracles/`, outside the npm package.
- Assignment, network simplex and diagonal matching rescale extreme costs
  by powers of two. The shift preserves every matrix entry, even when
  costs span many orders of magnitude. The objective uses the plan's
  nonzero entries and an independent scale for the weights. Non-finite
  pricing, cycle sums or restored outputs return an error.
- The exact solver starts
  from a feasible basis (no big-M), keeps integer flows, and takes a pivot
  only when the cycle's reduced cost, summed from the cycle's own costs with
  error-free sums, is certainly negative; termination follows from strongly
  feasible trees (Cunningham), not from a pivot cap (`emd.rs` module notes).
- The exact solver's output is certified in tests by LP duality
  (`emd::tests::certify`, which calls `certificate::verify`): primal feasible, and
  complementary slackness plus the dual infeasibility a plan could exploit
  within `tol` times the cost the plan moves (the rule is in `verify`'s doc
  comment). The persistence-diagram variant (diagonal start, pruned arcs) is
  checked against the certified full LP, pivot-by-pivot tree invariants
  included.
- Hot loops sum in a source-fixed order (fixed lanes, register tiles), so
  the vectorised `exp`, the reductions and the matrix product give the same
  bits natively and in wasm; only the platform `ln` may differ in the last bit.
- The GPU kernel is validated against the f64 CPU solver on every CI run
  with a GPU (see `benchmarks/gpu_parity_*.md` for the expected agreement).

## Precision

CPU is f64 throughout. GPU is f32: with coordinates scaled to O(1) the
usable floor is `ε / max C ≳ 1e-4`; below that, or when a sparse plan is
required, use `emd` on the CPU. WGSL has no `−inf`: `−1e30` stands in for
log of a zero weight and all `exp` arguments are clamped.

## Relationship to topolab TDA

`@topolab/tda` and `@topolab/ot` are separate wasm modules with
separate linear memories and the same module shape (`load`, `unload`,
`isLoaded`, `version`, then plain functions). They exchange flat typed
arrays by copy. Both packages export `diagramWasserstein(D, E, { order,
internalP })` and `diagramBottleneck(D, E)` with the same names, options,
defaults and results (decision u1), on one homology dimension's pairs as
flat `[birth, death, …]` arrays; topolab TDA's Rust module is a copy of
`ot-core::persistence`. Semi-discrete OT (M2) will take
regular-triangulation output as arrays. Neither module links the other.
