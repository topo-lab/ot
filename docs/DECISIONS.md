# Architecture decision records

Date of the initial set: 2026-09-14. Each ADR states the decision, the reasoning that made it, what it rules out, and what would reopen it. Sources for the toolchain claims are in the "Sources" list at the end.

## ADR-001 Language: Rust for the CPU core

Decision. The CPU solvers (`crates/ot-core`) are written in Rust, compiled to `wasm32-unknown-unknown` with `wasm-bindgen`. No C++ in this repository.

Reasoning.
- Kernel speed is a wash. rustc and clang both lower to LLVM; no credible 2024 to 2026 benchmark separates them on numerical wasm code. What differs is the surroundings.
- Rust defaults are the right defaults for this workload: `&mut` is `noalias` (mat-vec loops vectorise without `__restrict`), no `-ffast-math` foot-guns. Reductions vectorise through fixed lanes rather than reassociation (ADR-008), so the minimum supported Rust is set by the dependencies, not by the vectorised code (1.86 since criterion 0.8, a benchmark dependency). Bounds checks are confined to a handful of hot loops and removed with `chunks_exact` and iterators.
- No Emscripten runtime. `wasm-bindgen` emits glue only; there is no libc/libc++ layer, no Embind registration tables, and the wasm feature floor (`bulk-memory`, `nontrapping-fptoint`, `simd128`) is set in `.cargo/config.toml`.
- Test and bench tooling is native: `cargo test`, `proptest`, `criterion`, `wasm-bindgen-test` in headless Chrome. The network simplex is property-tested against an LP-duality certificate, which is exactly the kind of test the C++ side of tda-wasm lacks.
- Toolchain weight and pinning: `rustup` + `rust-toolchain.toml` + an exact `wasm-bindgen-cli` pin is lighter and more reproducible than emsdk, which does not follow semantic versioning.
- The bindings ecosystem is maintained: after the rustwasm org was sunset in July 2025, wasm-bindgen, web-sys, wasm-pack and gloo moved to the `wasm-bindgen` org with new maintainers; wasm-bindgen 0.2.128 shipped 2026-09-04.

What C++ would have won. Stable shared-memory threads (Emscripten pthreads) and direct linking to Geogram/GUDHI. Neither binds for v1: parallelism comes from WebGPU and worker-per-instance batches (ADR-006), and geometry stays in tda-wasm (ADR-004).

Reopen if. Stable Rust gains wasm threads without `-Zbuild-std`, or the semi-discrete solver needs Geogram in-process (watch Emscripten's experimental `-sWASM_BINDGEN`, PR 27208).

## ADR-002 GPU: TypeScript + WGSL kernels, not wgpu-in-wasm

Decision. GPU acceleration lives in the npm package (`packages/ot-wasm/gpu/*.wgsl` driven from TypeScript). The wasm module never touches WebGPU.

Reasoning.
- `wgpu` on the web does not expose `subgroups` (native-only feature as of wgpu 30), while Chrome has shipped subgroup reductions since 134. The log-sum-exp row reduction is the whole game; losing subgroup ops from Rust is unacceptable.
- Bundle size: wgpu-core + naga add several hundred KB to the wasm for nothing the browser does not already provide.
- Async: every WebGPU call on the web is a promise; driving that from wasm needs `wasm-bindgen-futures` and has a history of poll/spawn pitfalls. From TypeScript it is ordinary `await`.
- Testability: WGSL kernels run in headless Chrome against the CPU f64 reference with a documented tolerance, with the same code the app ships.
- The GPU layer is language-agnostic and can serve tda-wasm later.

Cost. Two languages and a small orchestration layer; one copy per call from wasm memory into a `GPUBuffer` via `queue.writeBuffer`, the same as any language.

## ADR-003 Provenance: write from the papers, POT as oracle only, and name every derived part

Decision. The solvers are Rust written from the primary papers cited in each module header. No third-party solver code is vendored or linked. One part is derived from another project's source: the pivot of the network simplex in `emd.rs` (block search, leaving arc, flow change, tree and potential updates) follows LEMON 1.3.1's `NetworkSimplex` (`lemon/network_simplex.h`, Boost Software License 1.0). `emd.rs` names the functions it follows, and `THIRD_PARTY_LICENSES.md` carries LEMON's copyright notice and the licence text. POT (MIT) is used only to generate JSON fixtures at development time (`scripts/gen_fixtures.py`); it is never shipped.

Reasoning.
- The permissive candidates (POT/LEMON network simplex under BSL-1.0 + MIT, Hera's BSD-3 directories, FastEMD BSD-3, exploragram BSD-3) are all C++. Linking them means binding C++ to Rust for wasm (no C toolchain on `wasm32-unknown-unknown`; the Emscripten target is Tier 2 and ABI-fragile), so the code is Rust throughout.
- Code taken from another project keeps that project's notice obligations (BSL-1.0: the notice in source copies, not in object code; BSD-3: the text in shipped documentation). Naming each such part in its file header and in `THIRD_PARTY_LICENSES.md` keeps them checkable.
- The GPL and unlicensed candidates (transport R, otmap core, Komiske Wasserstein, DomainDecomposition, pysdot, SinkhornAutoDiff) are excluded outright.
- The algorithm memo (`RESEARCH_ALGORITHMS.md`) gives update rules precise enough to implement; the LP-duality certificate for the exact solver and POT fixtures for everything else make correctness checkable without trusting any source.

Rule. A module that implements an algorithm cites the paper (authors, year, venue, arXiv/DOI) in its header. A module that follows another project's code (identifiers, statement order, comments, constants) names the project, the file and the functions in its header and carries the licence notice in `THIRD_PARTY_LICENSES.md`. A module that follows another project's conventions without its code says so in its documentation (`barycenter.rs` and POT's barycenter conventions).

Correction (2026-10-10). Until this date this ADR (titled "Clean-room: reimplement from papers, port nothing"), the README and `THIRD_PARTY_LICENSES.md` said that no code was ported and that `emd.rs` was "an original Rust implementation, not a translation" of LEMON. Compared with LEMON 1.3.1, `update_tree_structure` and `find_leaving_arc` follow `updateTreeStructure` and `findLeavingArc` identifier for identifier (`thread_continue`, `par_stem`, `dirty_revs`, `old_rev_thread`, `last_succ`) and statement for statement, and the block search, flow change and potential update follow LEMON as well. The notice was added and the statements corrected; the other modules were compared with POT 0.9.6, SciPy's `linear_sum_assignment`, a LAPJV implementation, GUDHI, Hera and the `exp` of fdlibm, musl, Cephes and SLEEF, and share no code with them beyond the names and defaults listed in `THIRD_PARTY_LICENSES.md` ("Design references").

## ADR-004 Two wasm modules exchange typed-array copies, never memory

Decision. tda-wasm (C++/Emscripten) and ot-wasm (Rust/wasm-bindgen) are separate modules with separate linear memories. Data crosses as `Float64Array`/`Float32Array` copies.

Reasoning. One `memcpy`-class copy per call is negligible against an `O(n² log n)` solver. Sharing an imported `WebAssembly.Memory` is technically possible but the two allocators would fight over one heap. Typed-array views into wasm memory are invalidated by memory growth in both toolchains, so the TypeScript wrapper builds short-lived views per call and never caches them.

Amended (2026-10-06). `emd` is the exception: the module keeps a scratch region (`emd_reserve`), and the wrapper keeps one `Float64Array` view of the whole memory, writes `a`, `b` and the costs into the region through it, calls `emd_run`, and copies the output out once. Memory growth detaches the view's buffer (its length drops to 0); the wrapper checks that before writing and again after the solve, which may grow the memory, and builds the view again. With the other changes of the same series, a 1 × 1 `emd` call went from 0.52 to 0.14 µs (Node 24); at n = 8 the whole call is 0.47 µs, where per-call views and wasm-bindgen's argument copies were a large share. The two-module rule (no shared memory between tda-wasm and ot-wasm) is unchanged.

Consequence for semi-discrete OT (roadmap M2). Regular triangulations come out of tda-wasm's Geogram PSM as flat index arrays; ot-wasm consumes them.

## ADR-005 Precision: f64 on CPU, f32 on GPU with a documented floor

Decision. `ot-core` is f64 throughout. WGSL kernels are f32 (WGSL has no f64). The GPU path documents and enforces `ε/‖C‖∞ ≥ 1e-4`; below that the caller is routed to the CPU path.

Reasoning. With `|f|,|g| ~ ‖C‖∞` the LSE argument `(f_i + g_j − C_ij)/ε` carries absolute error about `3·‖C‖∞·2⁻²⁴/ε` in f32, so 1 % plan accuracy needs `ε ≳ 2·10⁻⁵ ‖C‖∞` and `1e-4` is the safe floor. Exact solvers (network simplex, later Newton) stay f64 on CPU with reduced-cost tolerance `1e-12·‖C‖∞`. Coordinates are centred and scaled to the unit box before upload so `|x−y|²` is computed directly, not as `|x|²+|y|²−2⟨x,y⟩`. WGSL finite-math rules: clamp LSE arguments, initialise running maxima to `-1e30`, never test NaN in shaders.

## ADR-006 No shared-memory threads in v1

Decision. v1 wasm is single-threaded. Parallelism is (a) WebGPU for dense Sinkhorn-shaped work and (b) one wasm instance per Web Worker for embarrassingly parallel batches of small problems.

Reasoning. `wasm-bindgen-rayon` 1.3 still requires a pinned nightly plus `-Zbuild-std` and `+atomics,+bulk-memory`, and since Rust 1.92 shared memory must be requested explicitly through link args. Both toolchains need COOP/COEP headers for `SharedArrayBuffer`, a hosting constraint on the product side regardless of language.

Reopen if. Profiling shows a CPU-bound workload that the GPU cannot take (dense network simplex at n ≈ 4000) and rayon on stable becomes available.

## ADR-007 Sinkhorn default: stabilised kernel scaling (2026-10-04)

Decision. `Method::Log` (the default) runs Schmitzer's stabilised scaling: potentials split as `f = f̂ + ε ln u`, multiplicative sweeps on `K̂ = exp((f̂ + ĝ − C)/ε)`, absorption into `f̂, ĝ` at every ε level and whenever a scaling leaves `[1/τ, τ]` (`τ = 1e30`), and a log-domain sweep whenever a kernel row or column sum vanishes. The symmetric (divergence) and unbalanced solvers and Gromov–Wasserstein's inner solve use the same kernel. Coarse ε levels are warm starts: they stop at a marginal error of `1e-3` of the mass (balanced) or a potential change below `ε/10` per sweep (unbalanced), and halving ε reuses the kernel as `(u K̂ v)²` without exponentials; the target level is always rebuilt with `exp` and iterated to `tol`.

Reasoning. Same fixed point and stopping rule as the log-domain iteration, but a sweep is one fused pass over `K̂` (two mat-vecs) instead of `2nm` exponentials, and the row-marginal error is read off the row update, so it is tested every sweep for free. Measured in wasm against the log-domain path with the same inputs: the kernel alone gave 40–55× on balanced Sinkhorn (n = 512–2048); with the coarse-level rule, 72–105× (n = 1024–2048, ε = 0.01–0.05, tol 1e-6), 86× unbalanced, 111× divergence. Converging coarse levels to `1e-9` had made ε-scaling slower than no scaling at moderate ε (n = 2048, ε = 0.05: 133 sweeps against 42).

Reopen if. A problem class shows kernel absorption churn (many rebuilds per level), or the f32 GPU path needs a different stabilisation.

Amended 2026-10-05 (ADR-009): with over-relaxed sweeps the ε-scaling warm starts are skipped when `max C − min C ≤ 1500 ε`; at smaller ε they run as described above.

## ADR-008 Vectorisation without `algebraic_*` (MSRV stays 1.85) (2026-10-04)

Decision. Hot reductions keep 4 or 8 independent partial sums in fixed lanes combined in a fixed order (`crates/ot-core/src/fastmath.rs`), and `Σ exp` is a map into a buffer followed by such a sum. No `algebraic_add`/`algebraic_mul` (stable only since Rust 1.98), so `rust-version` stays 1.85. Amended 2026-10-25: `rust-version` is 1.86, which criterion 0.8 (the benchmark harness, a dev-dependency) requires; the vectorised code still needs nothing newer than 1.85.

Reasoning. Checked with `wasm-dis` and timed in Node: an 8-lane dot product vectorises (f64x2) and runs at 0.20 ns per element against 0.45 for an `algebraic_add` loop; the fused 4-row kernel sweep at 0.268 against 0.282 for the 2-row `algebraic_*` prototype; only `Σ exp` is slower (2.41 against 2.25 ns per element). Fixed lanes also fix the summation order in the source, so the vectorised `exp` and every lane reduction give the same bits on native targets and in wasm. Two traps: a lane reduction fused with the `exp` body stays scalar (hence the buffer), and multi-row lane accumulators sharing one input stay scalar (hence one 8-lane dot per row, rows fused only in the axpy).

## ADR-009 Over-relaxed scaling with a monotone safeguard; ε-scaling only for large spread/ε (2026-10-05)

Decision. The scaling solvers (balanced `Method::Log`, KL-unbalanced, IBP barycenters) over-relax their updates, `x ← x + ω (x* − x)` in log-scalings (Thibault, Chizat, Dossal, Papadakis 2021), with ω chosen per solve: plain steps until two consecutive error ratios agree within 10 %, then `ω = 2/(1 + √(1 − λ))` from the plain rate λ, refined upwards with Young's relation `(μ + ω − 1)² = ω² λ μ` while the observed rate μ exceeds `ω − 1`, capped at 1.9, reset to 1 after 10 sweeps without a new minimum (`crates/ot-core/src/relax.rs`). Every coordinate takes the relaxed step only if it does not decrease its term of the dual objective (else the plain step), so each half-step is a dual ascent for any ω. The balanced stopping test adds the column error of the current iterate (no longer zero once `v` is relaxed), read off the column update for free. With over-relaxation on, ε-scaling is skipped when `max C − min C ≤ 1500 ε`. Options `overrelaxation` (default `true`) keep the plain iteration available.

Reasoning. Same fixed points and stopping rules, so the results move only within `tol`, but on the comparison inputs (n = 1024–2048, uniform weights, squared distances in the unit square, tol 1e-6) the sweeps dropped from 191 to 39–45 at ε = 0.01, 49–51 to 20–21 at ε = 0.05, 126 to 34–40 for KL-unbalanced (ε = 0.05, ρ = 1) and 103–116 to 39–40 iterations for IBP (n = 256–512, k = 4, ε = 0.002). POT's default `ot.sinkhorn` (Sinkhorn–Knopp: 200–220 iterations at ε = 0.01, 40 at ε = 0.05), which the first comparison had left out, was faster than the previous solver at ε = 0.05 (n = 2048: 92 against 133 ms in single runs); it is now 1.7–5× slower (`benchmarks/python_comparison/RESULTS.md`). Relaxed sweeps from zero beat the ε-scaling warm starts below spread/ε ≈ 1500 (39 against 81 sweeps at 190, 98 against 164 at 940, tied at 1880, 445 against 306 at 3760), hence the threshold. A first ω estimated from the early, fast transient was too small (1.37 where 1.63 was right); Young's relation corrects it from the rate observed at that ω, and ignoring rates at or below `ω − 1` (oscillation) keeps the correction from overshooting to the cap.

Reopen if. A problem class shows the safeguard rejecting most relaxed steps (the solve then degrades to plain sweeps), or ε-scaling with relaxed coarse levels beats the 1500 threshold rule.

Amended 2026-10-25: `Method::Dense` over-relaxes its target-level updates the same way (it keeps the full ε-scaling schedule) and screens every sweep with the row error of the `u` update plus the column error of the previous `v` update, at no extra mat-vec. Plain dense sweeps did not converge on the docs quick-start problem at ε = 0.1 (marginal error 1.9e-7 after the default 10,000 sweeps; the plain rate there is λ = 1 − 9.1e-5); relaxed, they converge in 3289. `overrelaxation: false` keeps plain dense sweeps.

## ADR-010 IBP barycenters on stabilised kernels (2026-10-05)

Decision. Plain IBP runs on `K = exp(−C/ε)` shared by all problems, one fused pass per problem computing `K̂ v`, the new `u` and `K̂ᵀu` (the balanced kernel pass), with per-problem absorption into `F̂_k, Ĝ_k` and an own kernel once a scaling leaves `[1/τ, τ]`, and a log-domain iteration when a row or column sum vanishes; over-relaxed as in ADR-009, the `v`-step safeguarded per column with the constraint `Σ_k λ_k G_k = 0` preserved. The log-domain IBP remains for the debiased variant and as the fallback.

Reasoning. The log-domain form evaluated `2 k n²` exponentials per iteration; POT's default `method='sinkhorn'` (multiplicative updates on `K`) was 20–25× faster on the comparison inputs (n = 256–512, k = 4, ε = 0.002), whose kernel is representable (smallest entry e^−500). The kernel form does `2 k n²` multiply-adds instead and, with over-relaxation, 39–40 iterations instead of 103–116.

## ADR-011 Gromov–Wasserstein: f32 gradient products until the step is small (2026-10-05)

Decision. `entropic_gromov_wasserstein` computes the two `n³` products of the gradient in f32 (f32x4 register tiles, 44 GFLOP/s in wasm against 24.6 for f64x2) until the plan moves by less than 1e-7 per outer step (`‖P_new − P‖_F`), then in f64 to the tolerance; f64 takes over early if the f32 steps go 50 steps without a new minimum. `GromovOptions::mixed_precision` (default `true`) turns it off.

Reasoning. Wasm SIMD has no f64 FMA, so the f64 product runs at ~25 GFLOP/s against ~45 for single-threaded OpenBLAS (NumPy `matmul` on 256³ and 1024³ in the comparison), and n = 256 GW was 0.82× POT; with this, 1.12× (n = 128: 2.1×). The outer iteration contracts near its fixed point, so an inexact gradient early on does not move where it ends: on the comparison inputs (n = 128, 256, ε = 0.05) the outer iteration counts are unchanged and the plans differ from the all-f64 run by 2.3e-9 and 7.4e-10 in L1. f32 products alone stall the step near 2e-8 (measured with the GPU product), so the switch sits at 1e-7. The product tiles were measured in wasm on 256³: 2×16 24.6 / 44.0 GFLOP/s (f64 / f32), 4×8 23.2 / 42.2, 4×16 and 8×8 spill (≤ 18).

Amended (2026-10-05, size sweep). At n = 512 the f64 phase was 46 of 170 outer steps and GW was 0.92× to 1.00× POT (3.24 against 3.00 s in one sweep, 3.23 against 3.24 s in another). Now, at the switch, `D P D'ᵀ` is computed once in f64 and then kept up to date with f32 products of the plan's change `D (P − P_prev) D'ᵀ`, added in f64; full f64 products only close the iteration, which ends only on an f64 step within the tolerance (the increment phase hands over at the tolerance, or after 50 steps without a new minimum). The change between steps is small, so each f32 product errs by `√n · 2⁻²⁴` of a small quantity and the sum of those errors stays far below what moves the plan by the tolerance. With the inner Sinkhorn run to a tenth of the last outer step instead of always to 1e-12: n = 512 2.53 s in the size sweep (1.30× POT's 3.29 s there; the same POT call took 3.00 to 3.29 s across runs), outer steps 170 (one more, the closing f64 step), plan within 7.5e-8 in L1 of the all-f64 run (n = 64–512: ≤ 1.2e-7, objective within 2e-10).

Reopen if. Relaxed SIMD (`f64x2.relaxed_madd`) ships in Safari, which would allow an FMA build of the f64 product.

## ADR-012 Exact network simplex: feasible start, integer masses, certified pivots (2026-10-05)

Decision. `emd` and the diagram matching start from a feasible forest (greedy by rows; diagrams: every point to the other side's diagonal) whose trees hang from an artificial root by arcs of cost 0 and flow 0 that point to the root. Masses become integers: whole multiples of the smallest positive mass when they are, otherwise rounded on a `2^-K` grid with `Σa · 2^K < 2⁵²`. An arc enters only when its reduced cost, summed over its cycle from the cycle's own costs with error-free sums, is certainly negative; the incrementally updated potentials only choose candidates. Before the solve ends, a full pass recomputes the potentials in double-double and sums the cycle of every arc whose reduced cost is not certainly non-negative; if it finds an improvement, the search prices with double-double potentials from then on. The leaving arc follows Cunningham's rule. `EmdOptions::rel_tol` is removed.

Reasoning. Every rule that compared a reduced cost with a fixed or global scale failed on some input: the `+1` in the artificial cost `(max C + 1)(n + m + 1)` (costs × 1e-150 came back up to 315 % above the optimum), `1e-12 · max C` (clusters 10⁶ apart at `q = 3`: 18 %), the potentials themselves (weighted clusters 10³ apart: 2.3e-7) and the `4 (n + m)` cap on the exact phase, which ended the first two (raising it made them exact; the third stayed). Summing the cycle makes each decision depend only on the costs it involves, and large potentials never enter the sum. Integer flows make Cunningham's termination argument exact (a degenerate pivot changes no flow and raises the potentials of the subtree it moves; a non-degenerate one lowers the cost by exactly `δ |rc|`) and remove the rounding residue of floating-point flows. On the comparison inputs the new solver is 4–16 % faster (for `emd` the greedy start saves 6–7 % of the pivots); exactness costs time only where the potentials dwarf the costs they separate (clusters of different sizes 10⁶ apart, `n = 1000`: 98 ms natively against 26 ms for the same points without the shift). With integer costs, which tie, the rounding of `kC` can make one optimal plan strictly better, so plans may differ across scales there; the property test asks for the same plan only for costs without ties.

Reopen if. Weights that span more than `2⁵²` of the total mass must keep their smallest masses (the `2^-K` grid rounds masses below `2⁻⁵² Σa` away), or a double-double pricing kernel becomes cheap enough to use from the start.

## ADR-013 GpuMatmul: wasm below the GPU round trip, a portable kernel, no subgroup matrices (2026-10-06)

Decision. `GpuMatmul.multiply` and `chain` compute products of at most 2·180³ flops in wasm (`ot_core::linalg::matmul_f32`, the 2×16 f32 register tiles of the GW gradient) and larger ones with one portable WGSL kernel: 32×64 tile per 64-thread workgroup, 4×8 per thread, vec4 loads, rows padded with zeros to whole vec4. Inputs go through one staging buffer kept mapped between calls. `upload` / `product` / `read` keep matrices on the GPU. The kernel uses neither `subgroups` nor `chromium-experimental-subgroup-matrix`.

Reasoning. A GPU call costs at least 0.25–0.3 ms in Chrome (a synchronised dispatch), which is n ≈ 190 of wasm f32 arithmetic at 40–45 GFLOP/s; the paths tie there. On the M2 Ultra the kernel runs at 8.0 TFLOP/s at n = 2048 against 5.2 for the 64×64 / 4×4 scalar kernel it replaces; 45 tile shapes, register prefetch, two workgroup buffers, an unrolled k loop, a grouped workgroup order and A shared by `subgroupShuffle` (3.2) all measured slower (`benchmarks/gpu_matmul_2026-10-06.md`), so there is no subgroup variant to fall back from. Subgroup matrices reach 10.6–12.4 TFLOP/s, still 0.7× of MPS on resident matrices, and Chrome exposes them only behind `--enable-unsafe-webgpu`, so web pages cannot use them. The staging buffer halves upload time from 1 MB up (16 MB: 1.3 against 2.8 ms with `writeBuffer`). The wasm path ties NumPy's f64 product and does not beat it: without a fused multiply-add, f32x4 in wasm does what f64x2 FMA does per instruction. Smaller tiles for m < 16 (n = 8: 0.69 → 0.45 µs) cost 2 KB of the 3 KB left under the wasm budget and were left out.

Reopen if. Chrome or Safari ship subgroup matrices without a flag (a kernel exists in `benchmarks/gpu_matmul/kernels.html`); WebGPU gains shared host memory or cheaper readbacks (transfers decide host-array calls from n = 1024); relaxed SIMD ships in Safari (an FMA build of the wasm path); or the wasm budget grows (the m < 16 tiles).

Export (2026-10-06). Kept, as an experimental API: `GpuMatmul`, `GpuMatrix` and `GpuMatmulOptions` are exported from `ot-wasm/experimental` only, not from the package root (`@topolab/ot-wasm/experimental` since 0.2.0, ADR-015, where `release()` and `destroy()` became `dispose()`).

## ADR-014 Square problems with equal masses: shortest augmenting paths, then an exact certificate (2026-10-06)

Decision. `emd` solves an `n × n` problem whose masses are all equal (`n ≤ 512`) as an assignment first: Jonker–Volgenant shortest augmenting paths (column reduction, then Dijkstra from each free row) on rounded prices, then an exact LP certificate of the assignment found; without one, the network simplex (ADR-012) runs as before. The certificate takes float row potentials, lowered along the arcs the search left tight so that those arcs pass the screen, and column potentials held exactly as TwoSum pairs; it screens every arc in floating point against a per-arc bound proven sufficient (`emd/assignment.rs`, `Work::certify`) and settles each arc it does not pass by its exact sign (Shewchuk's expansions), lowering a row potential where one is negative, at most `4n + 8` times. Integer costs below 2⁵¹ are screened exactly. In wasm the search's two loops use `core::arch::wasm32` SIMD; each has a scalar twin that makes the same operations, so native tests see the bits wasm computes.

Reasoning. SciPy's `linear_sum_assignment` was faster than `emd` at n = 8 and 32 (`emd` at 0.73× and 0.72× on d56320f): the simplex starts from a feasible tree and needs dozens of pivots at n = 16 (27–44 on random points), each pricing a block of arcs and updating the tree, where the assignment search scans a few rows per free row. Rounded prices make the search fast but prove nothing; the certificate makes the answer exact without trusting them, and an assignment that is not optimal has no certificate, so a wrong turn of the search costs time, never exactness. The screen's bound follows each arc's own magnitude: with the row's largest cost in it, one far pair (clusters 10⁶ apart) made the bound larger than the near costs' gaps, and from n = 64 the corrections ran out (0.25× SciPy, the simplex answering after the search). Lowering the potentials along the tight arcs spares continuous costs the exact checks (Euclidean distances in 3-D, n = 32: from up to 431 exact checks and 14 corrections to none). Measured in wasm (Node 24): against the simplex, 1.3–6.8× faster from n = 16 to 512 on squared distances between random points, 0.64–1.7× at n = 1024–2048 depending on the points, hence `n ≤ 512`; against SciPy, at least 1.31× on each of 168 instances from n = 2 to 512 (squared distances in the unit square, the size sweep's costs) and at least 1.09× on 320 instances of squared and plain Euclidean distances, uniform, integer and far-apart-cluster costs at n = 4 to 128.

Reopen if. Geometric costs at `n ≤ 512` show the long augmenting paths they show at `n ≥ 1024`, a cheaper exact certificate appears (the certificate takes about 15 % of a solve at n = 16), or relaxed SIMD changes the balance between the search's latency and its arithmetic.

## ADR-015 Public API 0.2: one package shape, plain data, POT's names where they are good practice (2026-10-10)

Decision. The npm package is `@topolab/ot-wasm` 0.2.0, with the API of the 2026-10 review (rows s1–s5, g1–g14, u1–u4, o1–o9, p1–p5, approved 2026-10-10) and no aliases: `load(source?)`, `unload()`, `isLoaded()`, `version()`, then plain functions; results are plain objects of typed arrays, numbers and booleans; a variant is an option, not a name; a bad argument is a `TypeError` or `RangeError` naming the parameter, a failure inside the engine an `Error`, with no classes or codes of the package's own; entry points `.`, `./experimental`, `./ot.wasm` and `./package.json`, each pinned by `test/exports.test.mjs` against the README. The 0.1-to-0.2 migration table is in `docs/DEVELOPMENT_HISTORY.md` ("The public API of the 2026-10 review"); 0.1 was internal and never published.

Conventions inherited from POT, SciPy and GUDHI, kept where they are good practice or forced by the mathematics:
- Kept: the cost matrix `M` and the potentials `f`, `g` (Sinkhorn) and `u`, `v` (exact OT), POT's names, which the papers use; `"minkowski"` in `pairwiseCost` as SciPy's `cdist` and POT's `ot.dist` define it, the p-norm distance `(Σ_k |x_k − y_k|^p)^{1/p}` (0.1 returned its p-th power under the same name; the `W_p` ground cost is that power, which the caller takes, as with POT); `reg` for ε; `regM` for the KL penalty ρ (POT's `reg_m`), now also on the GPU, where `reach` meant ρ while GeomLoss's `reach` means ρ^(1/p); POT's argument order `(C1, C2, a, b)` for Gromov–Wasserstein; POT's return conventions for the one-dimensional and sliced Wasserstein (`wasserstein1d` returns `W_p^p` with `p = 1` by default, `slicedWasserstein` returns `W_p` with `p = 2`), so results match POT call for call; GUDHI's `internalP = Infinity`; row-major flat matrices (NumPy's and POT's layout); the dense `plan` in `emd`'s result (what POT's `ot.emd` returns), beside the sparse `support` and `mass`.
- Dropped: POT's and GUDHI's `p`, `q` for the marginal weights of Gromov–Wasserstein (`a`, `b` as everywhere else; `p` only names an exponent); GUDHI's default Wasserstein order for diagrams (GUDHI 1, Dionysus and giotto-tda 2, so `order` has no default); `transportCost`, `gwDist` and `otXY` for the objective (`cost`, `costXY`); the bare `d` argument beside a flat point array (`{ coords, d }`); a verifier result that is an empty string when the check passes (`{ ok, reason }`); positional optional arguments (`maxPivots`, `tol`, `seed`, `p`, POT's style); POT's `numItermax` and `stopThr` (`maxIter`, `tol`, as in 0.1).

Reasoning. Every app keeps one engine per thread, so a module of functions after `load` has no instance to name (g1); results posted from a worker must arrive whole, which a class with getters did not (g9); one name per quantity across functions (g11, g13) and options for variants (g3) leave nothing to remember per function. `emd` now copies its result into one buffer whose views are the result's own properties: about 0.3 µs more per call than building them on first read (n = 8: 0.37 → 0.69 µs reading the cost, 0.67 → 0.72 µs reading the plan; at most 6 % from n = 128; Node 24.4, alternating rounds), which makes n = 8 a tie with SciPy's `linear_sum_assignment` where f3cb552 was 1.85× faster. Lazy own properties (getters on the result object, which `structuredClone` would read) were measured slower still: 1.0 µs at n = 8 with five getters, 0.86 µs with one for the dense plan. The wasm layer translates `ot-core`'s parameter names into the API's (`api::Names`) so that `ot-core`, and the copy of its persistence module in `@topolab/tda-wasm`, keep their Rust names.

Rules out. Aliases or deprecated names for 0.1 calls; results with methods; error codes; exporting built files other than the binary; a name of another library's for a different quantity (a second Minkowski metric or an exponent option for the power is not added either).

Reopen if. An app needs several engines in one thread (then `Ot.load()` returning an instance, g1's other option), or a caller needs `emd` at n ≤ 8 in a loop where 0.3 µs matters (then a call that returns only the cost, as POT's `emd2`).

## ADR-016 Name: topolab OT, npm package `@topolab/ot` (2026-11-01)

Decision. The library is topolab OT and its npm package `@topolab/ot`; the package shape of ADR-015 is unchanged. The repository, the crates (`ot-core`, `ot-wasm`) and the binary `ot.wasm` keep their names.

Reasoning. topolab records decision 0014: a library is named for what it computes, not for one binding. The core is Rust, this package is its WebAssembly build, and a Python binding will call the same Rust. Nothing was published, so no alias is kept.

## Recommended stack (versions as of 2026-09-14)

| Component | Choice |
|---|---|
| Toolchain | Rust stable 1.98.1 pinned in `rust-toolchain.toml`, target `wasm32-unknown-unknown`; no nightly in the default path |
| Bindings | `wasm-bindgen` 0.2.129 with `wasm-bindgen-cli` at the identical version; `js-sys` 0.3.x; `wasm-bindgen-futures` only if async is ever needed |
| Optimizer | binaryen `wasm-opt -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int`; optional second build with `--enable-relaxed-simd` (Safari lacks relaxed-simd through 26.5; select at load time with `wasm-feature-detect`) |
| Numerics | own loops in `ot-core` (zero runtime deps): vectorisable `exp` and fixed-lane reductions (`fastmath.rs`, ADR-008), register-tiled matrix product (`linalg.rs`); `faer` 0.24 only if dense linear algebra beyond that is needed |
| GPU | TypeScript + WGSL with `@webgpu/types`; feature-gated on `subgroups`, `shader-f16`, `timestamp-query` |
| Tests | `cargo test` + POT fixtures (`crates/ot-core/tests/oracle.rs`), `proptest` for the simplex, `criterion` native benches, `wasm-bindgen-test` in headless Chrome, Vitest + Playwright for WGSL kernels |
| Profiles | `[profile.release] opt-level=3, lto="fat", codegen-units=1, panic="abort", debug=0`; never `debug=2` on wasm (30 to 40x slower compiles from a Register-Stackify pathology) |

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| No stable Rust wasm threads | v1 single-threaded + GPU; worker-per-instance for batches; rayon on pinned nightly as an opt-in build later |
| Safari lacks relaxed-simd; relaxed FMA nondeterministic | Dual build selected in JS; exact ops in pivoting; documented tolerance for Sinkhorn |
| wgpu does not expose subgroups on web | Not applicable once GPU is TS+WGSL; if wgpu is ever needed, treat subgroups as unavailable |
| Firefox WebGPU incomplete (Linux 2026, Intel Macs) | CPU path is always present; GPU is an accelerator, never required |
| Memory growth invalidates typed-array views | Never cache views, except `emd`'s view of its scratch region, rebuilt whenever its buffer is detached (checked before writing and after the solve; ADR-004 amended); otherwise re-derive from `memory.buffer` per call; reserve capacity up front in hot loops |
| Own network simplex correctness | LP-duality certificate on random instances, structural invariant checker in tests, POT fixtures to 1e-9 |
| Two-module data marshalling cost | One copy per call, measured in CI; pass diagrams as flat `Float64Array` |
| wasm-bindgen/CLI version skew | Exact pin in `Cargo.lock` and installer; CI fails on mismatch |
| Slow wasm compiles with debug info | `debug = 0` in wasm profiles |
| Future need for Geogram in-process | Watch Emscripten `-sWASM_BINDGEN` (PR 27208); until then keep geometry in tda-wasm and pass arrays |
| Team has C++ precedent, not Rust | Keep the TS wrapper conventions identical to tda-wasm (ptr/len handles, ESM, `web,worker,node`); first milestone includes a Rust Wasserstein call comparable to the existing Hera-based one |

## Sources

- Rust 1.98.1: https://blog.rust-lang.org/2026/09/03/Rust-1.98.1/ ; Emscripten ChangeLog: https://github.com/emscripten-core/emscripten/blob/main/ChangeLog.md ; JetBrains Rust vs C++ 2026: https://blog.jetbrains.com/rust/2025/12/16/rust-vs-cpp-comparison-for-2026/
- wasm32-unknown-unknown target notes: https://doc.rust-lang.org/rustc/platform-support/wasm32-unknown-unknown.html ; wasm compile-time pathology: https://00f.net/2026/08/19/why-compiling-rust-to-webassembly-is-slow/
- wasm-bindgen-rayon: https://github.com/RReverser/wasm-bindgen-rayon ; shared memory link args since 1.92: https://github.com/rust-lang/rust/pull/147225 ; Emscripten pthreads: https://emscripten.org/docs/porting/pthreads.html
- relaxed-simd in stable Rust: https://github.com/rust-lang/rust/issues/111196 ; browser support: https://caniuse.com/wf-wasm-simd-relaxed ; portable_simd tracking: https://github.com/rust-lang/rust/issues/86656
- wgpu features (subgroups native-only): https://docs.rs/wgpu/latest/wgpu/struct.Features.html , https://github.com/gfx-rs/wgpu/issues/5555 ; emdawnwebgpu: https://github.com/google/dawn/blob/main/src/emdawnwebgpu/pkg/README.md
- WGSL spec: https://www.w3.org/TR/WGSL/ ; Chrome 134 subgroups: https://developer.chrome.com/blog/new-in-webgpu-134 ; implementation status: https://github.com/gpuweb/gpuweb/wiki/Implementation-Status ; Safari 26: https://webkit.org/blog/17333/webkit-features-in-safari-26-0/
- rustwasm org sunset and new maintainers: https://blog.rust-lang.org/inside-rust/2025/07/21/sunsetting-the-rustwasm-github-org ; life after wasm-pack: https://nickb.dev/blog/life-after-wasm-pack-an-opinionated-deconstruction/
- Typed-array view hazards: https://docs.rs/js-sys/latest/js_sys/struct.Float32Array.html , https://emscripten.org/docs/porting/connecting_cpp_and_javascript/embind.html
- Emscripten unified wasm-bindgen support (experimental): https://github.com/emscripten-core/emscripten/pull/27208
- faer / pulp / wide / nalgebra wasm notes: https://crates.io/crates/faer , https://crates.io/crates/pulp , https://crates.io/crates/wide , https://www.nalgebra.rs/docs/user_guide/wasm_and_embedded_targets/
