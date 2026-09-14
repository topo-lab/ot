# Team roster

Topolab convention: small team, no committees. Every role below is a hat one person wears on a PR, not a department. A PR is reviewed by whoever owns the paths it touches plus one other hat; the review question listed for each role is asked verbatim in the review.

## Research mathematicians (optimal transport theory)

Responsibilities. Choose algorithms from the primary literature and write the update rules into module headers precisely enough to implement without reading the code. Own the ε schedules, the convergence criteria, and the correctness certificates (LP duality for exact solvers, marginal residuals for Sinkhorn, isometry invariance for GW). Keep `docs/RESEARCH_ALGORITHMS.md` current with 2025 to 2026 results worth adopting (Acc-Sinkhorn, BCDNS, KMT Newton).

Owns. `docs/RESEARCH_ALGORITHMS.md`, module doc-comments in `crates/ot-core/src/*.rs`, the mathematical content of `crates/ot-core/tests/oracle.rs`.

Definition of done for M1. Every shipped solver cites its paper, states its problem in one displayed formula, and has at least one closed-form or certificate test that does not depend on POT.

Review question. "Which equation in the cited paper does this loop implement, and what test would fail if the sign were wrong?"

## Numerical analyst

Responsibilities. Precision budgets for f32 on GPU (the `ε/‖C‖∞ ≥ 1e-4` floor), log-sum-exp formulation, running max/sum accumulators, stopping rules that cost one reduction, reduced-cost tolerances for the simplex, behaviour on zero weights and degenerate costs.

Owns. `crates/ot-core/src/util.rs`, tolerance constants across `ot-core`, the tolerance tables in `packages/ot-wasm/gpu/*.ts` tests, ADR-005.

Definition of done for M1. GPU Sinkhorn agrees with CPU f64 within the documented bound on the fixture set; every `exp` in WGSL has a clamped argument; every solver returns an error rather than NaN on bad input.

Review question. "What is the worst-case magnitude of the argument to `exp` here, and in which precision?"

## Software architect

Responsibilities. Workspace layout, the CPU/GPU split, the public API shape (flat `Float64Array` in, result structs out, no owned `Vec` returns across the wasm boundary), the ADR log, and the integration contract with tda-wasm.

Owns. `Cargo.toml`, `.cargo/config.toml`, `crates/ot-wasm/src/lib.rs` (binding surface), `packages/ot-wasm/src/index.ts` (public API), `docs/DECISIONS.md`.

Definition of done for M1. One npm package exposes CPU and GPU entry points with the same TypeScript types; adding a solver touches `ot-core`, one binding function, and one TS wrapper, nothing else.

Review question. "Does this change the public API or an ADR, and if so where is the ADR update?"

## Staff engineer: Rust core

Responsibilities. `ot-core` implementation quality: zero runtime dependencies, `#![forbid(unsafe_code)]`, row-major dense slices, loops written so LLVM vectorises them for simd128, no allocation inside iteration loops.

Owns. `crates/ot-core/src/**`, `crates/ot-core/benches/`.

Definition of done for M1. `cargo test --release` green (unit + oracle), `cargo clippy -D warnings` clean, criterion baselines recorded for Sinkhorn and EMD at n = 128, 512, 1024.

Review question. "Is there an allocation or a bounds check inside the hot loop, and did criterion move?"

## Staff engineer: WASM bindings and TypeScript package

Responsibilities. `wasm-bindgen` surface with `ptr/len` accessors, typed-array views built per call (never cached; memory growth invalidates them), ESM package that works in `web`, `worker`, and `node` like tda-wasm, `initialize()`/`dispose()` lifecycle, `.d.ts` quality.

Owns. `crates/ot-wasm/`, `packages/ot-wasm/src/`, `packages/ot-wasm/package.json`, `scripts/build_wasm.sh`.

Definition of done for M1. `npm run build` produces `dist/` with the `.wasm`, glue, and types; `wasm-bindgen-test` and Node tests pass; the `.wasm` size is under the budget in CI.

Review question. "Can this typed-array view outlive a call that might grow memory?"

## Staff engineer: WebGPU kernels

Responsibilities. WGSL kernels for the log-domain Sinkhorn half-steps with on-the-fly cost and tiled online LSE, residual reduction, subgroup path with workgroup-memory fallback, feature and limit detection at runtime, batching over `workgroup_id.y` for symmetric terms and barycenters.

Owns. `packages/ot-wasm/gpu/**`.

Definition of done for M1. `sinkhorn.wgsl` passes the CPU-parity test in headless Chrome on the fixture set; no per-iteration readback; runs on an adapter without `subgroups`.

Review question. "What happens on an adapter with `maxComputeWorkgroupStorageSize = 16384` and no subgroups?"

## Staff engineer: CI and benchmarks

Responsibilities. GitHub Actions matrix (native Linux + macOS, wasm build, headless-Chrome GPU tests), wasm size budget, criterion baselines committed as JSON, browser bench page, fixture regeneration check (fixtures must match `scripts/gen_fixtures.py` output).

Owns. `.github/workflows/`, `benchmarks/`, `scripts/gen_fixtures.py` (execution, not content).

Definition of done for M1. CI green on push; a PR that regresses Sinkhorn n=1024 by more than 10 % fails.

Review question. "Which CI job would have caught this if it were wrong?"

## Designer

Responsibilities. API ergonomics (option structs with sensible defaults, names that match the literature: `reg`, `reg_m`, `blur`), the demo/playground page (point clouds in, plan and potentials out, ε slider), docs information architecture (README → docs → module docs), error messages a user can act on.

Owns. `README.md` structure, `packages/ot-wasm/demo/`, `docs/` navigation, error strings in `crates/ot-core/src/error.rs`.

Definition of done for M1. A first-time user can compute `W₂` between two point clouds from the README in under ten lines; the demo runs on CPU and GPU with a visible toggle.

Review question. "Would someone who knows OT but not this repo guess this name and default?"

## OSS licence and compliance officer (added role)

Responsibilities. Enforce ADR-003 (clean-room): no vendored solver code, paper citations in headers, `THIRD_PARTY_LICENSES.md` accurate (currently: no third-party code in the wasm; POT is a dev-time oracle). Reviews any new dependency for licence and wasm portability.

Owns. `LICENSE`, `THIRD_PARTY_LICENSES.md`, `docs/RESEARCH_LIBRARIES.md`, the dependency lists in `Cargo.toml` and `package.json`.

Definition of done for M1. `cargo tree` shows zero runtime dependencies for `ot-core`; every module header cites its sources; no GPL/LGPL/unlicensed code anywhere in the tree.

Review question. "Where did this code come from, and does the header say so?"

## QA and benchmark engineer (added role)

Responsibilities. Fixture design (which sizes, which ε, which degenerate cases), oracle selection (POT, closed forms, certificates), tolerance justification, perf budgets per solver and size, regression tracking.

Owns. `test/fixtures/`, `crates/ot-core/tests/`, `packages/ot-wasm/test/`, `benchmarks/results/` baselines.

Definition of done for M1. Every solver has a POT fixture test and at least one non-POT test; fixture JSON is reproducible from the script; perf budgets written down in `docs/ROADMAP.md`.

Review question. "What is the oracle for this behaviour, and why is the tolerance what it is?"

## DevRel and technical writer (added role)

Responsibilities. README, changelog, migration notes from tda-wasm's Hera Wasserstein call, worked examples (colour transfer, shape matching, diagram distances), release notes for the eventual public launch.

Owns. `README.md` prose, `CHANGELOG.md`, `examples/`.

Definition of done for M1. README shows install, one CPU example, one GPU example, the precision caveat, and the licence statement; CHANGELOG has a 0.1.0 entry.

Review question. "Is this documented where a user would look first?"
