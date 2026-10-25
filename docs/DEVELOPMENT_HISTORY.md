# Development history

The development record of `@topolab/ot-wasm` before its first public release.
It is kept as the evidence record that docs/DECISIONS.md, the benchmarks and
the tests cite: what changed, why, and the measurements and oracles that
checked it. The dates are development dates, not releases: no version below
was published. Changes from the first public release on are in
[CHANGELOG.md](../CHANGELOG.md).

## Release preparation (2026-10-13 to 2026-10-25)

### Fixed: `load()` in Node, stalled Sinkhorn cold starts, `Vec` contract (2026-10-25)

- `load()` without an argument now works in Node (20, 22 and 24): the packaged
  binary is read from the file with `node:fs` instead of `fetch`, which does not
  read `file:` URLs there. A `file:` URL (or its string) passed to `load` is read
  the same way. `node:fs` is reached through `process.getBuiltinModule` (or an
  import whose specifier is built at run time), so browser bundles see no
  dependency on it; in a browser `load()` still fetches the binary that the
  bundler emits for the glue's `new URL(…, import.meta.url)`, and the shipped
  types still need neither the DOM lib nor `@types/node`. The README examples
  call `load()` in Node; the consumer test loads with `load()` first in its
  DOM-free Node project, then from the bytes, a `file:` URL and a compiled module.
- Balanced `sinkhorn` (default `method: "log"` with over-relaxation) no longer
  stalls on a cold start. For a cost spread below 1500 ε it skips the ε-scaling
  levels and starts at the target ε from zero, which can enter a phase in which
  the marginal error falls only like `1/t`: the README's three points with
  `reg: 0.05` ran 10,000 sweeps and stopped at a marginal error of 4.4e-5
  (`converged: false`), and `reg` 0.02 and 0.01 did the same. Now, when the
  error does not halve over a window of 50 sweeps, the solve starts again from
  zero on the ε-scaling schedule within the same `maxIter` (179 sweeps at 0.05,
  181 at 0.01, cost 1.333333). `sinkhornUnbalanced` is unchanged: a finite
  `regM` contracts, and with `regM: Infinity` (balanced) the same three points
  still stall; the restart there would put the binary over its 256 KiB budget,
  so the README points balanced problems to `sinkhorn`. Results on the comparison
  inputs (n = 512 and 1024, ε from 0.05 to 5e-4) are unchanged sweep for sweep;
  the README example at `reg: 0.1`, whose final rate is slow, takes 3612 sweeps
  instead of 2896 and gives the same printed values.
- `sinkhorn(..., { method: "dense" })` converges on the docs quick-start
  problem (three points, uniform weights) at `reg: 0.1`. Its plan is close to a
  permutation, so plain Sinkhorn sweeps contract at λ = 1 − 9.1e-5 there (about
  11,000 sweeps per e-fold of the error), and the dense method, the only one
  without over-relaxation, stopped at a marginal error of 1.9e-7 after 10,000
  sweeps (`converged: false`). The kernel did not underflow (smallest entry
  e^−130), so the log-domain fallback correctly stayed off; plain log-domain
  sweeps stall the same way. The dense method now over-relaxes its target-level
  sweeps as `method: "log"` does and screens every sweep at no extra mat-vec:
  3289 sweeps at 0.1, 170 at 0.05, costs within 2.4e-10 relative of a 50-digit
  Newton solution and POT `sinkhorn2`. `overrelaxation: false` now applies to
  the dense method as well.
- `Vec` stays `Float64Array | number[]`, as in `@topolab/tda-wasm`: TypeScript
  (4.9 to 7.1) already rejects a `Float32Array` or other typed array there, and
  the run-time check throws a `TypeError` naming the parameter. Both are now
  pinned: `@ts-expect-error` lines in the consumer test and a run-time test of
  the CPU solvers. Convert with `Float64Array.from(v)`.
- The README's TypeScript examples are type-checked after the quick start by
  `test/readme_examples.test.mjs`, besides the JavaScript examples it runs.

### Fixed: `LoadSource` compiles without the DOM lib (2026-10-24)

- `LoadSource` (the argument of `load`) no longer names the DOM-only types
  `RequestInfo`, `BufferSource` and `WebAssembly.Module`, and no shipped
  declaration names `WebAssembly.Memory`. It is now
  `string | Request | URL | Response | ArrayBuffer | ArrayBufferView`, a
  compiled module, or a promise of one of these. A Node project with
  `lib: ["ES2022"]`, `@types/node` and `skipLibCheck: false` now compiles
  against the package; the consumer test's Node configuration no longer adds
  the DOM lib. A compiled module is typed `WebAssembly.Module` where the DOM
  lib declares it and `object` otherwise; numbers and other primitives are
  rejected (`load(42)` was accepted before). Runtime behaviour is unchanged.

### Release preparation (2026-10-21)

Nothing was published and no repository setting changed; the licence is unchanged.

- README rewritten for a newcomer: an `npm install` line, requirements, a quick
  start that is run by a test, an Errors section for `TOO_LARGE`, stability labels,
  the platforms tested, and the reviewed pipeline results (Stage S and Stage M,
  Apple M2 Ultra, one thread, 2026-10-20) in place of the 2026-10-05 numbers. The
  old ratios ("89 of the 92", "252 of the 271", Sinkhorn 21 against 105 ms) are
  gone, and the in-repo benchmark documents carry a status note.
- In Node, `load()` without an argument cannot fetch the binary (`fetch` does not
  read `file:` URLs); the README now reads the file and passes the bytes.
- `capacityReference` no longer has a `report` field; `functionId`, `phaseId`,
  `recoveryMilliseconds` and `inUseBytes` are marked `@internal`.
- Runtime notices for every crate compiled into the wasm are generated from
  `cargo metadata` (`scripts/runtime_notices.mjs`), with the Unicode-3.0 text of
  `unicode-ident`, the Rust standard library parts and `memory-phase`;
  `TEST_DATA_NOTICES.md` carries the licence texts of the copied POT, OTT and
  SciPy test inputs.
- References to private research folders, reports and agent files are removed
  from tracked files, and `repo_hygiene.test.mjs` fails if one returns (the
  `report15` key of `diagram_wasserstein_bits.json` is now `emscripten_pow`; no
  value changes). Copied files whose recorded SHA-256 changed because of this
  (`musl-math/src/lib.rs`, `musl-math-oracle/examples/bench.rs`,
  `f64_lane_reads.mjs`, `rosetta_probe.mjs`) say so in their `UPSTREAM.json`.
- One spelling, topolab; security reports to security@topolab.ai; `author` in
  `package.json`; `publish = false` on `memory-phase`; `ubuntu-24.04` pinned in
  CI; Dependabot (monthly: github-actions, cargo, npm); an npm publish workflow
  with provenance that is disabled (manual dispatch, repository variable
  `NPM_PUBLISH_ENABLED`, protected environment `npm-publish`).

- Certify balanced Sinkhorn convergence and reported residual against the
  plan reconstructed from exported potentials, including symmetric, dense and
  log-fallback paths. Previously an internal kernel residual could pass while
  `sinkhornPlan` exceeded `tol`. Failed checks continue within the budget;
  certificate statistics still supply the report without a reporting rescan.
  Retain the established kernel-cost arithmetic and all recorded oracle fixtures.

- Report checked wasm32 vector Layout overflows as `TOO_LARGE`, with wide requested
  bytes, phase, input metadata and the single-allocation ceiling. Preserve native
  allocation expressions and all numerical fixtures.

- Name large allocation stages, format memory sizes in MiB/GiB, and offer
  rounded-down fresh-instance fit estimates with growth methods and labelled
  benchmark references. Exercise each estimate at 64 MiB; retain exact bytes
  and unknown live usage in the typed error details.

- Record wasm allocator failure without allocating diagnostics; recover every engine call by replacing the instance from the compiled module. Throw typed `TOO_LARGE` details; invalidate old handles and keep the next call usable. Empty-record traps remain internal errors. Restore native algorithms and document OS/native abort behavior.




### Release preparation (2026-10-13)

- Guard diagram Wasserstein's dense cost matrix at 16,777,216 entries before
  allocation; accepted results retain their exact-distance contract.
- Prepare reviewed npm archives and exercise installed-package/worker imports
  locally, without changing repository visibility or publishing anything.
## Internal development, 2026-09-14 to 2026-10-13 (unpublished)

- Add data-only upstream OT regression fixtures with pinned provenance for
  POT, SciPy, LEMON and OTT-JAX, explicit scope exclusions and disagreement
  records, including deferred batched, large-matrix and projected-quantile
  inputs. Harvest tools and inventories live outside the repository.

### Every f64x2 lane read goes through an integer lane, for Rosetta for Linux (2026-10-17)

No result changed, on any engine.

- On Rosetta for Linux (Docker Desktop's linux/amd64 containers on Apple
  silicon, and other Linux VMs that use Rosetta) a scalar floating-point
  instruction that reads a register last written by `movhlps`/`vmovhlps`
  or by a VEX vector load (`vmovdqu`, `vmovups`, ...) gets the value the
  register held before. V8 emits those for `f64x2.extract_lane` (lane 1;
  lane 0 of a loaded or reloaded v128), in Liftoff and TurboFan, and
  @topolab/tda-wasm computed wrong 4D Čech radii there without an error.
  macOS's Rosetta (x86-64 Node on an Apple-silicon Mac), x86-64 hardware
  and arm64 are not affected.
- This module had 191 such reads (96 lane 0, 95 lane 1) in Sinkhorn
  (log, dense, symmetric), unbalanced Sinkhorn, barycenters, the network
  simplex and the assignment solver, Gromov–Wasserstein and the cost
  checks. No wrong value was observed from them under Rosetta for Linux:
  1,662 API cases (every public solver, sizes 3 to 101, dimensions 1 to 8)
  gave the same bits as on arm64 on Node 24.22.0 and 22.23.3, in Liftoff
  and TurboFan, and the test suite passed there. Whether a read goes wrong
  depends on V8's register allocation, so it was not safe either.
- `scripts/build_wasm.sh` now rewrites, after `wasm-opt`, each
  `f64x2.extract_lane k` into `i64x2.extract_lane k; f64.reinterpret_i64`
  (`scripts/f64_lane_reads.mjs`), which V8 moves through a general-purpose
  register; when `wasm-dis` is installed, binaryen's reading of the result
  must show no floating-point lane read. Both forms are bit moves: the
  1,662 cases give the same bits before and after on arm64, and V8's code
  for the module under Rosetta for Linux has no `movhlps` (95 in Liftoff,
  162 in TurboFan before). The wasm grows by 191 bytes to 258,575 (budget
  262,144); on Apple M2 Ultra (Node 24) Sinkhorn (log and dense),
  unbalanced Sinkhorn, `emd`, `diagramWasserstein` and `diagramBottleneck`
  retire 0.02% to 0.32% more instructions, with the same results.
- `scripts/f64_lane_reads.mjs` and its test probe
  `packages/ot-wasm/test/fixtures/rosetta_probe.mjs` are copies of
  tda-wasm's at 54c731cd, recorded with their SHA-256 in
  `scripts/f64_lane_reads.UPSTREAM.json` and kept by
  `scripts/sync-f64-lane-reads.mjs` (`--check` in npm test, `--compare`,
  `--from`), as `crates/musl-math` is.
  `packages/ot-wasm/test/rosetta_lane_reads.test.mjs` checks that the
  shipped module has no floating-point lane read and that the rewrite keeps
  every bit; `scripts/rosetta_check.sh` (`npm run test:rosetta`) runs a
  probe of both faults and the test suite in a linux/amd64 container, on
  demand.

### `diagramWasserstein` takes musl's `pow` (2026-10-16)

A change of result bits, not of the API.

- `crates/ot-core/src/persistence.rs` computes its powers (the ground
  metric `L_p` for a finite `internalP` other than 1 and 2, the diagonal
  factor, the costs for an order other than 1 and 2, and the final root)
  with `musl_math::pow` instead of `f64::powf`. `crates/musl-math` is a copy
  of @topolab/tda-wasm's `rust/musl-math`, a port of the `pow` (and `exp`,
  `log`, `hypot`) of Emscripten 4.0.15's musl, checked against musl's
  recorded results on 5.2 million random cases and the edge cases, natively
  and on `wasm32-unknown-unknown` (`crates/musl-math-oracle`,
  `crates/ot-wasm/tests/musl_math.rs`). `scripts/sync-musl-math.mjs` keeps
  the copy equal to tda-wasm's (`--check` runs in `npm test`).
- Why: tda-wasm's copy of `persistence.rs` made the same change, so the two
  packages' `diagramWasserstein` gave different bits. Now they give the same
  distance bits and matching on the 1,410 results of
  `test/fixtures/diagram_wasserstein_bits.json` (recorded from tda-wasm's
  code; orders 1, 1.5, 2, 2.5, 3 by `internalP` 1, 1.063, 1.5, 2, 3 and
  `Infinity`).
- Effect on results: on that fixture the wasm before this change differed
  in 200 of 1,410 results: 170 distances by 1 ulp, 16 by 2 ulps, and 18
  matchings (tied costs, where an ulp in a cost picks another optimal
  matching). Natively (arm64 macOS) 54 of 1,410 differed. Order 1 with
  `internalP` 1, 2 or `Infinity` is unchanged (`pow(x, 1)` is exact), and
  so is `diagramBottleneck`. Order 2 with `internalP` 1, 2 or `Infinity`
  calls `pow` only for the final root, `pow(total, 0.5)`: before, the wasm's
  `powf(x, 0.5)` was `sqrt(x)` (correctly rounded); musl's `pow(x, 0.5)`
  differs from it by 1 ulp on about 0.11% of arguments (2,194 of 2,000,000
  measured in wasm), so such a distance can now be 1 ulp off the correctly
  rounded root, as tda-wasm's is. Elsewhere musl's `pow` is the correctly
  rounded one in about 99.75% of the arguments where it and Rust's differ
  (tda-wasm's measurement).
- The shipped wasm grows by 2,033 bytes with binaryen 123 (256,351 to
  258,384; budget 262,144).

### Sinkhorn `converged` certifies the reported residual (2026-10-15)

A behaviour change of `sinkhorn` and `sinkhornDivergence`, not a speedup.

- `sinkhorn` reports `converged: true` exactly when the reported L1
  `marginalError` is finite and at most `tol`. Before, `converged` said
  whether the in-loop stopping rule had fired. That rule tests an estimate
  computed during the sweep, which can round below `tol` while the full
  two-marginal residual is above it, and which skipped a `NaN` row. On main
  `a7df03e`, a dense 2 × 1 run at `tol: 1e-13` returned `converged: true`
  with `marginalError` 1.43e-13, and a symmetric problem with a zero-weight
  point far from the others at `reg: 0.001` returned `cost: NaN`,
  `marginalError: NaN`, `converged: true`. Now a candidate stop is checked
  against the full residual, and iteration continues within `maxIter` when
  the check fails. This applies to the `log` and `dense` methods, the dense
  method's log-domain fallback and the symmetric solve that `sinkhorn` uses
  when `a = b` and `M` is symmetric.
  With `maxIter: 0`, an initial plan that already meets `tol` is converged.
- Effect on results: some runs that returned `converged: true` now run to
  `maxIter` and return `false`. Over a 1,104-case comparison with main
  `a7df03e` (log and dense, symmetric and rectangular, zero weights, `reg`
  0.001 to 2, `tol` 0, 1e-13 and 1e-9, `maxIter` 0, 1 and 2000), 22 results
  change from `true` to `false`: 20 at `tol: 0` and 2 with the dense method
  at `tol: 1e-13`. No status changes at `tol: 1e-9`. Three other dense
  results at `tol: 1e-13` take 10 to 40 more sweeps. Over 3,240
  `sinkhornDivergence` cases, 11 change from `true` to `false`: 9 at
  `tol: 0`, and 2 (at `1e-13` and `1e-9`) whose self-solve residual is `NaN`.
  A run whose estimate meets `tol` while the full residual does not pays one
  more pass over the plan per such check.
- `sinkhornDivergence` reports `marginalError: NaN` when one of its three
  solves has a `NaN` residual; it used to report the largest of the others.
- The warm-started inner Sinkhorn solve of `gromovWasserstein` checks the
  plan it returns against its tolerance and continues when the check fails.
- Arithmetic: near the fixed point (`|r − 1| ≤ 1e-3`, `1 < ω ≤ 1.9`), the
  over-relaxed scaling update evaluates `r^(−ω)` with a fifth-degree
  binomial instead of `exp(−ω ln r)`; its truncation error is below 7.1e-18.
  This is used by `sinkhorn` (method `log`, `overrelaxation: true`) and
  `barycenter`. The log-domain fallback computes its weight logarithms only
  when it runs. In the 1,104-case comparison, 728 of the 744 results at
  positive tolerance are bit-identical to main; the largest differences
  over all 1,104 are 1.2e-14 in `cost`, 5.9e-14 in `f`, `g` and the plan and 4.4e-14 in
  `marginalError`. Over 6,480 `barycenter` cases (plain and debiased, `reg`
  0.01 to 1, `tol` 0 to 1e-10, `maxIter` 1 to 5000) no status changes;
  29 iteration counts change; converged barycenters differ by at most
  5.2e-13, budget-exhausted ones by at most 1.3e-9. Over 4,860
  `gromovWasserstein` cases one status changes: at `tol: 0` a run that
  exhausted 200 iterations now stops after 120 with a plan change of zero.
  `docs/SINKHORN-PERFORMANCE-EXPERIMENT-20261013.md` is the experiment record.

### `randomDirections` and `emdVerify` in Rust (2026-10-15)

The last two functions that computed in TypeScript now run in ot-core; the
TypeScript layer only checks arguments and moves typed arrays.

- **Behaviour change: both need `load()`** (they worked before it). Row
  added to `docs/MIGRATION-0.2.md`.
- **`randomDirections`** (`ot-core::directions`): the same xoshiro128**
  stream, bit for bit the TypeScript output on all 468 cases of
  `test/fixtures/random_directions.json` (counts 1–262,144, d 1–17, 13
  seeds), recorded from the TypeScript code before the port. The logarithm
  of the polar method (d ≥ 4) is fdlibm's `e_log.c` translated to Rust
  (`ot-core::fdlibm`, Sun Microsystems' notice in `THIRD_PARTY_LICENSES.md`).
  **Found while porting:** the TypeScript code called `Math.log`, which V8
  on arm64 compiles with fused multiply-adds (one ulp from fdlibm in 1.2 %
  of arguments) and on x86-64 does not, so its d ≥ 4 output depended on the
  host: 114 of the 234 d ≥ 4 fixture cases differ between arm64 and x86-64
  Node. The fixtures are the x86-64 recording (fdlibm as written); the Rust
  output is the same on every host. Directions are produced in pieces of
  32,768 values through a buffer wasm keeps, so wasm memory holds 256 KiB,
  not the output.
- **`emdVerify`** (`ot-core::certificate`): the same verdicts, reasons and
  error messages on all 216 cases of `test/fixtures/emd_verify.json`.
  `ot_core::emd::verify` is gone; `ot_core::certificate::verify(a, b, M,
  &result, tol)` replaces it and returns `Rejection::Problem` for a bad
  problem and `Rejection::Violation` for a defect of the result. **Where the
  two old implementations disagreed:** `emd::verify` checked the result's
  shapes and values before the masses' balance and reported a bad problem
  (weights, masses, `M`, `tol`) as a violation in other words; on 200,000
  random cases it reached the same verdict class as the TypeScript code
  except in the 7,469 where both kinds of defect were present. The
  TypeScript order (problem first, as `emd` checks it, then the result) is
  the documented API and is kept. Native messages spell numbers as
  JavaScript does (`ot-core::spell`).
- The old TypeScript code of both functions is a differential oracle in
  `packages/ot-wasm/test/oracles/` (not in the npm package): 2,000 random
  `randomDirections` calls and 20,000 `emdVerify` results agree.
- Speed (`benchmarks/rust_port/bench.mjs`, results with every load sample in
  `benchmarks/rust_port/results-2026-10-15.txt`): Node 24.4, Apple M2 Ultra,
  single thread, the old TypeScript code against the Rust behind the public
  API in 9 alternating rounds, outputs checked bit for bit first; started
  after three 1-minute load averages below 6 (5.68, 5.23, 5.23), 5.21–5.57
  during the run. Median µs per call, TypeScript / Rust:
  `randomDirections` d = 3: count 8 0.251 / 0.268 (0.94×), 64 0.522 / 0.585
  (0.89×), 512 2.65 / 3.33 (0.79×), 4096 20.3 / 21.0 (0.97×), 32,768
  259 / 155 (1.67×), 262,144 2092 / 1189 (1.76×). d = 17: 1.65× to 1.77×
  faster at every count (8: 1.99 / 1.20; 262,144: 64,313 / 40,827).
  `emdVerify` (n × n, the certificate holds): 1.18× (n = 8) to 1.55×
  (n = 64) faster. At d = 3 and 512 to 4,096 directions the Rust path is
  slower: a second run of only those sizes (15 rounds, load 5.55) measured
  0.88×–0.91× (512: 2.64 / 3.01 µs; 4,096: 17.8 / 19.8 µs), and 0.97–1.00×
  at 8 and 64. The cost is the copy out of wasm memory (the TypeScript code
  wrote into its result directly) plus a kernel no faster than V8's code
  for this loop; there is no TypeScript fast path.
- wasm size: 256,351 bytes with binaryen 123 on main 123b328 plus this
  change (245,602 without it; budget 262,144).


### Benchmarks: the size sweep against Python on 0.2 (2026-10-12)

`benchmarks/python_comparison/results/sweep.json` and its generated `SWEEP.md`:
the full CPU, Chrome WebGPU and torch MPS sweep on e74b564, through the 0.2
API, with the same inputs and protocol and five rounds, each runner started
only when the 1-minute load average was below 6. Of 271 timed comparisons,
253 are faster and 18 are not, all of them `GpuMatmul` against NumPy at
32 and 128 or against torch MPS; three faster ratios are below 1.1. The
1-minute load average when results were recorded ranged from 2.8 to 12.3
(median 4.2). Five comparison rows have no ratio because their Python calls
exceeded the time cap. Earlier medians retain the build that measured them,
including rows the 2026-10-06 report retained from 2026-10-05.

### The public API of the 2026-10 review (breaking)

The npm package is now `@topolab/ot-wasm` 0.2.0 (still `"private": true`;
crates stay unpublished), with the API approved on 2026-10-10 (rows s1–s5,
g1–g14, u1–u4, o1–o9, p1–p5 of the review) and no aliases or shims; the
reasons, and the conventions kept from POT, SciPy and GUDHI and those
dropped, are ADR-015 in `docs/DECISIONS.md`. `docs/MIGRATION-0.2.md` had the
table below with notes for apps (its text is at the end of this file).

- **Module.** `load(source?)` replaces `initOt` (async, idempotent, a failed
  load is retried); `unload()` drops the instance so its memory can be
  reclaimed (scripts/build_wasm.sh adds `__ot_unload` to the wasm-bindgen
  glue for it); `isLoaded()`; `version()` reports the package's version
  (workspace 0.1.0 → 0.2.0). A function that needs the module throws an
  `Error` before `load`.
- **Entry points.** `.`, `./experimental`, `./ot.wasm` (the binary) and
  `./package.json`; `./pkg/*` and `./gpu` are gone. Each entry point exports
  exactly the functions and types its README table lists, pinned by
  `test/exports.test.mjs`. `keywords` added.
- **Results are plain data.** `emd` returns own properties (views of one
  buffer) instead of a class whose arrays were getters, so a spread,
  `structuredClone` and `postMessage` keep `support`, `mass`, `u`, `v` and
  `plan`. This adds about 0.3 µs a call: at n = 8, 0.37 → 0.69 µs reading
  only the cost and 0.67 → 0.72 µs reading the plan; 4.8 → 5.4 µs at
  n = 32; at most 6 % from n = 128 to 2048 (Node 24.4, Apple M2 Ultra, the
  two builds in alternating rounds, medians of 7). Against SciPy's
  `linear_sum_assignment` (0.87 µs at n = 8 in the 2026-10-06 sweep) that
  makes n = 8 a tie. Getters on the result object itself, which a clone
  would read, measured slower (0.86–1.0 µs at n = 8).
- **Errors.** A wrong type is a `TypeError`, a value out of range a
  `RangeError`, both naming the parameter as the API does; the wasm layer
  translates ot-core's names (`cost` → `M`, `reg_m` → `regM`, `dgm1` → `D`,
  …) per export. A failure inside the engine (the exact solver's pivot
  guard, a missing WebGPU adapter) is an `Error`. GpuSinkhorn's and
  GpuMatmul's checks follow the same rule.
- **Names.** `M` for every cost matrix; `cost` for the objective
  everywhere (`costXY`, `costXX`, `costYY` in the divergence); `a`, `b` for
  weights (Gromov–Wasserstein's were `p`, `q`); `regM` on the GPU (was
  `reach`); `order` for the diagram Wasserstein order, now required.
- **Shapes.** Options objects for every optional argument; point clouds as
  `{ coords: Float64Array, d }`, with `pointCloud(rows)`;
  `gromovWasserstein(C1, C2, a, b, opts)` in POT's order;
  `wasserstein1d(x, y, { a, b, p })` with POT's default `p = 1` and uniform
  weights by default; `slicedWasserstein(x, y, { a, b, projections, p })`.
- **`emdVerify`** returns `{ ok, reason }`. A defect of the result's values
  is a violation in `reason`; a problem out of range (weights, masses, `M`,
  `tol`) throws a `RangeError`, as `emd` does; a result without `plan`, `u`
  or `v` is a `TypeError`.
- **`dispose()`** replaces `GpuMatmul.release()` and `GpuMatrix.destroy()`;
  both work with `using` in every engine (the method also sits under
  `Symbol.for("Symbol.dispose")`, as @topolab/tda-wasm's handles do). A
  disposed `GpuMatmul` refuses further calls and destroys the device its
  `create` made. `GpuSinkhorn` keeps nothing between solves and has no
  `dispose`.
- **`"minkowski"`** in `pairwiseCost` is the Minkowski distance
  `|x − y|_p = (Σ_k |x_k − y_k|^p)^{1/p}`, as in SciPy's `cdist` and POT's
  `ot.dist`; 0.1 returned its p-th power under the same name. For the `W_p`
  ground cost, raise the entries to `p`. `ot-core`'s `Metric::MinkowskiP` is
  `Metric::Minkowski`. Every term is scaled by the pair's largest coordinate
  difference before the power, so a distance is refused only when it
  exceeds the largest double (the bound is now `d^{1/p}` times twice the
  largest coordinate, not `d` times its p-th power), and `p = 10⁴` gives 1.1
  and 0.9 where the plain sum gives `∞` and 0. `test/fixtures/pairwise_cost.json`
  is regenerated by `scripts/gen_fixtures.py` (pinned versions) without the
  power, and a Rust oracle test now compares every metric with SciPy's
  `cdist` too.
- **`epsilonScaling`** outside {0} ∪ (0, 1) is a `RangeError` on the CPU, as
  it was on the GPU (a negative or NaN ratio silently meant no scaling).
- **Removed wasm exports** the TypeScript API never called:
  `sinkhorn_divergence_solve`, `barycenter_solve`, `gromov_solve`.
- **Benchmarks.** `js_bench.mjs` and `gpu_bench.html` call the 0.2 API and
  read the binary from `pkg/`; saved results keep their 0.1 field names for
  `report.py`.

wasm 245,713 → 247,302 bytes (binaryen 123), 14,842 under the 262,144-byte
budget. Tests: cargo 143 → 145, wasm-bindgen 4 → 5, npm 78 → 106,
WebGPU parity 19 → 21 checks plus the 17 safety assertions. Every POT,
SciPy, GUDHI, Hera and networkx fixture runs through the new API.

| 0.1 | 0.2 |
|---|---|
| **Package and loading** | |
| `import … from "ot-wasm"` | `import … from "@topolab/ot-wasm"` |
| `import { GpuSinkhorn } from "ot-wasm/gpu"` | `import { GpuSinkhorn } from "@topolab/ot-wasm"` |
| `import { GpuMatmul, GpuMatrix } from "ot-wasm/experimental"` | `import { GpuMatmul, GpuMatrix } from "@topolab/ot-wasm/experimental"` |
| `ot-wasm/pkg/ot_wasm_bg.wasm` (copied or imported by path) | `@topolab/ot-wasm/ot.wasm` |
| `ot-wasm/pkg/ot_wasm.js` and its exports (`sinkhorn_solve`, `emd_run`, …) | not exported; use the functions below |
| `await initOt()` | `await load()` |
| `await initOt(url)`, `initOt(bytes)`, `initOt(module)`, `initOt({ module_or_path })` | `await load(url)`, `load(bytes)`, `load(module)` |
| (none) | `unload()`, `isLoaded()` |
| `version()` (worked before `initOt`) | `version()` after `load()`; it throws before |
| **Point clouds and costs** | |
| flat `x` with a separate `d` | `{ coords: Float64Array, d }`; `pointCloud(rows)` converts nested arrays |
| `pairwiseCost(x, y, d)` | `pairwiseCost({ coords: x, d }, { coords: y, d })` |
| `pairwiseCost(x, y, d, metric, p)` | `pairwiseCost({ coords: x, d }, { coords: y, d }, { metric, p })` |
| `pairwiseCost(x, y, d, "minkowski", p)`: `\|x − y\|_p^p`, the p-th power of the Minkowski distance | `pairwiseCost(…, { metric: "minkowski", p })`: the Minkowski distance `\|x − y\|_p` itself (SciPy's `cdist`, POT's `ot.dist`); the 0.1 value is `.map((v) => v ** p)` of it |
| **Entropic OT** | |
| `sinkhorn(a, b, cost, opts).transportCost` | `sinkhorn(a, b, M, opts).cost` |
| `opts.epsilonScaling` negative, NaN or ≥ 1 (no scaling, or an error for ≥ 1) | `RangeError`; pass `0` for no scaling |
| `sinkhornPlan(a, b, cost, f, g, reg)` | `sinkhornPlan(a, b, M, f, g, reg)` (same positions) |
| `sinkhornDivergence(a, b, cXY, cXX, cYY, opts)` | `sinkhornDivergence(a, b, MXY, MXX, MYY, opts)` (same positions) |
| `.otXY`, `.otXX`, `.otYY` of the divergence | `.costXY`, `.costXX`, `.costYY` |
| `method`, `overrelaxation` in the divergence's options (ignored) | not in `EntropicOptions` (still ignored at run time) |
| `sinkhornUnbalanced(a, b, cost, opts).transportCost` | `sinkhornUnbalanced(a, b, M, opts).cost` |
| `method`, `overrelaxation` in the unbalanced options (ignored) | not in `UnbalancedOptions` (still ignored at run time) |
| **Exact OT** | |
| `emd(a, b, cost)` | `emd(a, b, M)` |
| `emd(a, b, cost, maxPivots)` | `emd(a, b, M, { maxPivots })` |
| `EmdResult`, a class whose `support`, `mass`, `u`, `v`, `plan` were getters (a spread or `postMessage` kept only `cost` and `pivots`) | a plain object: a spread, `structuredClone` and `postMessage` keep every field |
| `emdVerify(a, b, cost, r) === ""` | `emdVerify(a, b, M, r).ok` |
| `emdVerify(a, b, cost, r)` (the violated condition) | `emdVerify(a, b, M, r).reason` |
| `emdVerify(a, b, cost, r, tol)` | `emdVerify(a, b, M, r, { tol })` |
| `emdVerify` with invalid weights, unequal masses or a bad `tol`: a violation string | `RangeError` naming the argument |
| `emdVerify` on a result without `plan`, `u` or `v`: a violation string | `TypeError` |
| **One-dimensional and sliced** | |
| `wasserstein1d(x, y, a, b)` (p = 2) | `wasserstein1d(x, y, { a, b, p: 2 })` |
| `wasserstein1d(x, y, a, b, p)` | `wasserstein1d(x, y, { a, b, p })`; omitted `a`, `b` are uniform |
| `slicedWasserstein(x, y, d, a, b, projections)` | `slicedWasserstein({ coords: x, d }, { coords: y, d }, { a, b, projections })` |
| `slicedWasserstein(x, y, d, a, b, projections, p)` | `slicedWasserstein({ coords: x, d }, { coords: y, d }, { a, b, projections, p })` |
| `randomDirections(l, d)` | `randomDirections(count, d)` |
| `randomDirections(l, d, seed)` | `randomDirections(count, d, { seed })` |
| **Barycenters and Gromov–Wasserstein** | |
| `barycenter(hists, n, cost, weights, opts)` | `barycenter(hists, n, M, weights, opts)` (same positions) |
| `gromovWasserstein(d1, p, d2, q, opts)` | `gromovWasserstein(C1, C2, a, b, opts)` (`C1 = d1`, `C2 = d2`, `a = p`, `b = q`) |
| `.gwDist` of the Gromov–Wasserstein result | `.cost` |
| **Persistence diagrams** | |
| `diagramWasserstein(dgm1, dgm2)` (order 1) | `diagramWasserstein(D, E, { order: 1 })`: `order` is required |
| `diagramWasserstein(dgm1, dgm2, { order, internalP })` | `diagramWasserstein(D, E, { order, internalP })` |
| `diagramBottleneck(dgm1, dgm2)` | `diagramBottleneck(D, E)` |
| **WebGPU** | |
| `solver.solve({ x, y, d, a, b }, opts)` | `solver.solve({ x: { coords: x, d }, y: { coords: y, d }, a, b }, opts)` |
| `solve` option `reach` | `regM` (the same ρ as `sinkhornUnbalanced`'s `regM`, POT's `reg_m`) |
| `.transportCost` of the GPU result | `.cost` |
| `GpuMatmul.release()` (the instance stayed usable) | `GpuMatmul.dispose()` or `using`; later calls throw, and a device that `create` made is destroyed |
| `GpuMatrix.destroy()` | `GpuMatrix.dispose()` or `using` |
| **Errors** | |
| every failure an `Error` | `TypeError` (wrong type), `RangeError` (out of range), `Error` (inside the engine, or before `load`) |
| `invalid parameter maxIter (max_iter)=1.5` | `maxIter must be an integer from 0 to 4294967295, got 1.5` |
| engine names in messages: `cost`, `reg_m`, `max_iter`, `epsilon_scaling`, `dgm1`, `dgm2`, `internal_p`, `p`/`q` (GW weights), `initial_plan` | the API's: `M`, `regM`, `maxIter`, `epsilonScaling`, `D`, `E`, `internalP`, `a`/`b`, `initialPlan` |
| **Types** | |
| `SinkhornResult.transportCost`, `UnbalancedResult.transportCost`, `GpuSinkhornResult.transportCost` | `.cost` |
| `SinkhornDivergenceResult.otXY`, `.otXX`, `.otYY` | `.costXY`, `.costXX`, `.costYY` |
| `GromovResult.gwDist` | `GromovResult.cost` |
| `GpuSinkhornProblem.d` | `x.d` and `y.d` |
| `GpuSinkhornOptions.reach` | `GpuSinkhornOptions.regM` |
| options typed inline (`SinkhornOptions & { regM }`, `{ reg; maxIter?; … }`) | `UnbalancedOptions`, `EntropicOptions`, `EmdOptions`, `EmdVerifyOptions`, `Wasserstein1dOptions`, `SlicedWassersteinOptions`, `RandomDirectionsOptions`, `BarycenterOptions`, `GromovOptions`, `DiagramWassersteinOptions`, `PairwiseCostOptions` |

### Earlier in 0.2.0

Preparation for a public repository (2026-10-10):

- **Attribution.** The network simplex pivot in `crates/ot-core/src/emd.rs`
  (`update_tree_structure`, `find_leaving_arc`, `change_flow`,
  `update_potential`, the walk to `join`, the block search) is derived from
  LEMON 1.3.1's `NetworkSimplex` (Boost Software License 1.0).
  `THIRD_PARTY_LICENSES.md` (and the npm package's copy) now carries LEMON's
  copyright notice and licence text, `emd.rs` names the functions, and the
  README, ADR-003, `docs/REFERENCES.md`, the crate descriptions and
  `CITATION.cff` no longer say that the code is clean-room or that nothing
  was ported. The other modules were compared with POT 0.9.6, SciPy, a
  LAPJV implementation, GUDHI, Hera and libm `exp` sources and share no code
  with them; the conventions they share are listed in
  `THIRD_PARTY_LICENSES.md`. `ot-core`'s licence field is `MIT AND BSL-1.0`.
- **No local paths in the wasm.** `scripts/build_wasm.sh` remaps the
  repository, target directory, rustc sysroot and cargo registry and git
  paths (a release build carried the cargo registry path under the build
  machine's home directory in a panic location), and
  `scripts/check_wasm_paths.mjs` fails the build and CI if a home,
  temporary, cargo or rustup path remains. wasm 245,729 → 245,713 bytes.
- **`emdVerify`** returns a violation instead of throwing a `TypeError`
  when the result has no `plan`, `u` or `v` (a spread or structured clone
  of an `EmdResult`, whose arrays are getters).
- **Package.** The tarball holds the wasm once: `dist/pkg/` re-exports
  `pkg/` instead of copying it (27 files instead of 29, one copy of the
  245,713-byte wasm instead of two).
  `homepage` and `bugs` added; `npm run docs` builds TypeDoc pages.
- **Crates** are `publish = false` and name the README.
- **CI.** Actions pinned by commit SHA, binaryen checked against its
  published SHA-256, `cargo doc` with `-D warnings`, the path check on the
  built package, and the self-hosted GPU job limited to manual runs in this
  repository.
- **Docs.** `CONTRIBUTING.md` and `SECURITY.md` added; `docs/TEAM.md`
  removed; `docs/RESEARCH_LIBRARIES.md` rewritten as a survey of related
  software and how ot-wasm uses each; internal wording removed from the
  roadmap; no local interpreter path in the benchmark instructions;
  rustdoc builds without warnings.

Audit fixes and numerical validation, ported (2026-10-10). The fixes of the
2026-09-26 pre-production audit (made 2026-10-01) and the numerical
validation of 2026-10-04/07 were written on 175a977 and kept uncommitted
(snapshot `wip/ot-audit-2026-10`); here they are re-implemented on the
solvers rewritten since. Tests: cargo 123 → 143, wasm-bindgen 3 → 4, npm
25 → 77, WebGPU parity 19 checks plus a `safety` result of 17 assertions.
wasm 261,546 → 245,729 bytes, 16,415 under the 262,144-byte budget: error
messages now spell their numbers in JavaScript, which keeps Rust's float
formatting out of the wasm (below).
Size sweep against 86b0808 (alternating rounds, medians): `emd` within
+2.4% at every size (minimum times within 2%), Sinkhorn, the divergence,
unbalanced Sinkhorn, GW, 1-D, sliced and `randomDirections` within the
noise (±5%); `pairwiseCost` 45 ns (11%) slower at n = 8 (the coordinate
checks), unchanged from n = 32; the barycenter as below.

From the audit:

- **Breaking:** `barycenter` returns `{ barycenter, iterations, converged,
  change, residual }` instead of a bare `Float64Array`, so an exhausted
  `maxIter` is no longer indistinguishable from a solution; the wasm export
  `barycenter_solve` packs `[iterations, converged, barycenter...]`, and
  `max_iter = 0` is `InvalidParameter("max_iter")` (it returned NaN).
- `emd::verify` / `emdVerify` fail closed: a tolerance that is not finite
  and non-negative, weights that are not finite and non-negative with a
  positive finite total, input masses that differ by more than the solver's
  relative 1e-9 (only such a difference is rescaled by `b'`), and a
  non-finite cost, plan entry, potential or reported cost are each refused
  with a message naming the field (`"potential v contains a non-finite
  entry"` replaces `"non-finite cost or potential"`). The certificate rule
  of 2026-10-05 (tolerances scaled by `S = Σ P |C|`) is kept: it is stricter
  than the `tol · max |C|` rule the audit branch still had.
- `initOt` (`src/init.ts`) no longer caches a rejected load; a later call
  retries.
- `GpuSinkhorn.solve` validates everything before its first allocation and
  destroys its buffers in a `finally` (a rejected input used to leave 2 to
  12 buffers behind): coordinates must be finite as f32 (`1e40` was ∞ on the
  device and the ε schedule never ended), the squared diameter within f32,
  `reg` a normal positive f32, `maxIter`, `checkEvery` and `levelSweeps` u32
  integers (`checkEvery` and `levelSweeps` at least 1, where 0 was clamped to
  1), balanced masses equal within a relative 1e-9; the ε schedule has at
  most 1024 levels, the target included (as on the CPU; the audit branch
  allowed 1024 coarse levels). `npm run test:gpu` adds a `safety` result
  (17 assertions, each case in a worker on its own device with
  `createBuffer`/`destroy` counted) and fails when it is missing.
- The npm package carries `LICENSE`, `THIRD_PARTY_LICENSES.md`, `README.md`
  and `docs/NUMERICAL_CONTRACTS.md`, byte-identical copies of the repo-root
  files (`npm test` fails on drift, `npm run sync:docs` refreshes them).
  `"private": true` stays (the audit snapshot dropped it without a note; the
  package is not to be published under its unscoped name).

From the numerical validation:

- **Barycenter:** `BarycenterResult::{change, residual}`; `converged` now
  requires both the histogram change and the largest L¹ marginal residual
  of the couplings (rows against each histogram, columns against `p`, which
  the over-relaxed `v`-step of ADR-010 leaves inexact, and for debiasing the
  self-coupling) to meet `tol`. Plain IBP reads the rows off the next
  iteration's `u`-pass and the columns off the `v`-step, so the test costs
  no pass over the kernels, but it takes more iterations: on the size
  sweep's inputs the residual was 1.5 to 730 times the change where the
  change alone stopped, and the certified stop takes 4–17 more iterations.
  At the sweep's `tol` (calibrated with the old rule) a call takes
  1.11–1.73× as long (n = 8 to 1024); at matched accuracy
  (`‖p − p_ref‖₁ ≤ 1e-6`, `tol` recalibrated by the sweep's rule: 3e-6 to
  1e-4 instead of 1e-7 to 3e-6) 0.94–1.10× (three alternating rounds each,
  medians). Histograms of different masses are refused, a problem of
  weight 0 no longer turns `log p` into NaN, `C/ε` and `1/ε` must be
  representable (`reg_numerical_range`), and a NaN iterate is an error.
  wasm `barycenter_detailed` returns `[iterations, converged, change,
  residual, p]`.
- **Gromov–Wasserstein:** **new** `GromovOptions::initial_plan` (a coupling
  of `p` and `q`; Rust struct literals need the field or
  `..Default::default()`) and `GromovResult::{change, marginal_error}`;
  `converged` also requires the last inner solve to have converged and the
  plan to be within its tolerance (a tenth of the previous outer step, 1e-12
  to 1e-4, as ADR-011 amended sets it; the validation branch had a fixed
  1e-12), so a loose outer `tol` cannot hide an exhausted
  `inner_max_iter`; the product start is divided by the total mass;
  asymmetric structures and overflowing `D²p` are refused. wasm
  `gromov_detailed` takes the inner budget and the initial plan; TypeScript
  `innerMaxIter`, `initialPlan`.
- **Sinkhorn divergence:** `sinkhornDivergence` returns `converged` (all
  three solves), `marginalError` (their largest) and `iterations` (their
  sum); wasm `sinkhorn_divergence_detailed`. `sinkhorn_divergence_solve`,
  `gromov_solve` and `barycenter_solve` stay, as thin wrappers over the
  detailed functions (one copy of each solver in the wasm).
- **Controls:** `tol` must be finite and non-negative in every iterative
  solver; every CPU ε schedule has at most 1024 levels
  (`epsilon_scaling_schedule_exceeds_1024`), also when the over-relaxed
  solvers skip ε-scaling (ADR-009), so whether a ratio is accepted does not
  depend on the costs; `reg` finite for barycenters and GW; Minkowski, 1-D
  and sliced exponents finite; weights whose total overflows refused.
  `UnbalancedOptions::reg_m = ∞` stays balanced Sinkhorn (2026-10-04; the
  audit branch refused it because it produced NaN there) and is now refused
  with `MassMismatch` for unequal masses, where the potentials drifted.
- **Costs and 1-D:** `pairwiseCost` refuses non-finite coordinates
  (`InvalidParameter("x" | "y")`) and costs that overflow (`InvalidCost`,
  checked row by row only when `d · (2 max |coordinate|)^q` could
  overflow); the 1-D quantile merge keeps every positive residual mass (the
  `MASS_TOL` threshold dropped slivers whose cost can be large); 1-D costs
  that overflow are refused; the sliced mean is taken incrementally.
- **TypeScript controls:** `d`, `n`, `l`, `maxIter`, `innerMaxIter`,
  `maxPivots` and `seed` must be integers in range (u32; `seed` a safe
  integer) instead of being truncated or wrapped at the wasm boundary;
  unknown metrics and methods are refused; `randomDirections` with `d = 0`
  is an error (it returned an empty array).
- **Oracles:** `test/fixtures/experimental.json` (POT 0.9.6: 16 debiased
  barycenters, 15 accepted and agreeing to 1e-7, one unresolved, plus a
  drifting stress case; 12 GW plans from three shared starts, agreeing to
  1e-8 in plan and objective with the mixed-precision GW of ADR-011) and
  `pairwise_cost.json` (SciPy `cdist`, every metric), both run in Node;
  `scripts/check_python_oracles.py` regenerates every Python oracle
  (POT, SciPy, GUDHI, networkx; pins in `scripts/requirements-oracles.txt`)
  in a temporary directory and runs the Node comparisons on it, and the
  manual CI job `oracle-check` runs it; `.github/actionlint.yaml`;
  `docs/NUMERICAL_CONTRACTS.md`.
- `scripts/build_wasm.sh` builds into a staging directory (the previous
  `pkg/` stays intact until both files are ready), honours
  `CARGO_TARGET_DIR`, refuses unknown modes, and strips the `producers` and
  `target_features` sections (250 bytes, no engine reads them).

Added by the port, to fit the wasm budget:

- **Error messages from wasm spell numbers as JavaScript does**
  (`String(x)`), with the same wording: `invalid parameter reg=inf` →
  `invalid parameter reg=Infinity`, `invalid parameter tol=-0.0000001` →
  `invalid parameter tol=-1e-7`, `balanced OT needs equal mass:
  sum(a)=0.0000001, sum(b)=0.0000002` → `… sum(a)=1e-7, sum(b)=2e-7`,
  `invalid parameter reg_numerical_range=0.000…0001` (307 zeros) →
  `…=1e-308`. The spelling differs only for ±∞, magnitudes below 1e-6 or
  from 1e21 (exponent notation) and −0 (now `0`); `NaN`, `0.5` and `2` are
  unchanged. `OtError::message_with(num)` holds the wording once: `Display`
  passes Rust's spelling (native messages are unchanged), the wasm bindings
  pass the imported global `String`, and `emd_error()` formats its stored
  error the same way. Every wasm error goes through these two paths; the
  TypeScript and GPU messages were already JavaScript's.

Tests adapted to this code's API: the spread copies of `emd` results in
`wrapper-honesty.test.mjs` (an `EmdResult` is a class whose `plan`, `u` and
`v` are getters, which a spread drops) now copy the fields; the `reg_m = ∞`
rejections (Rust and Node) assert balanced Sinkhorn for equal masses and
`MassMismatch` otherwise; this code's own tests expect the new `emdVerify`
message and the `d = 0` error of `randomDirections`. No test asserted a
number's spelling in a wasm message; a new one in `fixtures.test.mjs` pins
`Infinity`, `-1e-7` and the `emd` path, and `error.rs` pins that the caller
spells the numbers.

**wasm size: 245,729 bytes, 16,415 under the 262,144-byte budget** (Rust
1.98.1, binaryen 123), 15,817 less than 86b0808. Before the change above
the port was at 270,708 bytes (+9,162 over 86b0808: the barycenter +4,370
for its stopping certificate, validation and a second export, pairwise costs
+1,670, Gromov–Wasserstein +1,160, the divergence +710, data +584). The
change removed Rust's float formatting from the wasm: `<&f64 as
Display>::fmt` (14,031 bytes), `flt2dec`'s Dragon (`mul_pow10`, bignum
`mul_digits` and `mul_pow2`) and Grisu (`possibly_round`) pieces,
`digits_to_dec_str`, `Formatter::pad_formatted_parts` and
`write_formatted_parts`, `<OtError as Display>::fmt` and 3.7 KB of their
tables (−24,979 bytes in all; `OtError::message_with` adds 850). Also made
smaller without changing results or timings: the weight, balance and
tolerance checks out of line (−2.9 KB), the coordinate scan out of line
(−1.1 KB), the metadata sections (−250 B), and each plain-layout export
calls its detailed one, so every solver is compiled once.

`GpuMatmul` (2026-10-06, ADR-013, `benchmarks/gpu_matmul_2026-10-06.md`):
products too small for a GPU round trip run in wasm, the WGSL kernel is
about 1.5× faster, transfers are staged, and matrices can stay on the GPU.
Size sweep, n = 8 to 4096 (the `GpuMatmul` rows of `SWEEP.md`, re-measured
with 661bc20 in the same run): host-array `multiply` 0.338 → 0.00078 ms at
n = 8, 0.427 → 0.111 ms at 128, 11.2 → 6.03 ms at 2048, 57.7 → 27.6 ms at
4096. Against NumPy's f64 product: a tie at n = 8–128 (0.92–1.01×; was
0.002–0.26), faster from 256 (1.8–98×). Against torch on MPS with host
arrays: faster up to n = 512 (1.16× there; was 0.50), slower from 1024
(0.45–0.68×; was 0.22–0.37). Against torch's device tensors, with the
matrices resident (`product`): 1.12× at n = 8, 0.48–0.84× from 32.

- **wasm below the GPU round trip:** `multiply` and `chain` compute
  products of at most 2·180³ flops (`cpuMaxFlops`) with the new
  `ot_core::linalg::matmul_f32` (wasm export `matmul_f32`), the f32 kernel
  of the GW gradient, bit-identical to the naive f32 loop. Both paths take
  0.36 ms at n ≈ 190.
- **Kernel** (`gpu/matmul.wgsl`): 32×64 tile per 64-thread workgroup, 4×8
  per thread, vec4 loads, rows padded to whole vec4: 8.0 TFLOP/s at n = 2048
  and 8.4 at 4096 (kernel time; was 5.2 and 5.1). Subgroup shuffles, larger
  register tiles, prefetch and double buffering measured slower; the
  experimental `chromium-experimental-subgroup-matrix` path (only behind
  `--enable-unsafe-webgpu`) reaches 10.6 / 12.1 TFLOP/s and is measured by
  `benchmarks/gpu_matmul/run.mjs`, not shipped.
- **Transfers:** inputs go through one staging buffer that is mapped again
  as soon as a call has submitted its copies (16 MB: 1.3 instead of 2.8 ms
  with `writeBuffer`); the result array is written once while the GPU works,
  so its page faults are off the critical path (n = 2048: −1.1 ms).
- **new** `GpuMatrix` and `GpuMatmul.upload` / `product` / `read` / `sync`:
  matrices that stay on the GPU; `product(a, b, out?)` queues one dispatch.
- `GpuMatmul.create(device?, { cpuMaxFlops })` loads the wasm module (call
  `initOt` first for a custom location); without a device it requests the
  adapter's largest buffer limits. `GpuMatmulOptions` is exported.
- **moved** `GpuMatmul`, `GpuMatrix` and `GpuMatmulOptions` from the package
  root to `ot-wasm/experimental` (`src/experimental.ts`): the product stays,
  as an experimental API that may change or go away in any release; the
  root keeps `GpuSinkhorn`. `test/exports.test.mjs` pins which entry point
  exports what.
- Bench harness: `GpuMatmul` sweep sizes 256 and 4096 (drawn after the
  others, so the earlier inputs keep their bytes), a row for resident
  matrices against torch's device tensors, and `report_sweep.py` merges a
  partial re-run into the full report (`OTB_KEEP`).

Size sweeps (2026-10-05): every comparison in `benchmarks/python_comparison`
now also runs at 6–7 roughly log-spaced sizes from n = 8 up
(`run_sweep.sh`, `SWEEP.md`, `results/sweep.json`;
`results/sweep_e10e65f.json` is the same sweep on e10e65f), and the points
where ot-wasm was not faster were worked on. The runners now make untimed
calls for 50 ms before timing: V8 compiles wasm and JS in tiers, and a call
of a few microseconds is fully optimised only after thousands of calls (a
first sweep without this measured `emd` at n = 8 at 8.8 µs instead of 3.5).
On e10e65f ot-wasm was faster at 243 of the 257 (function, counterpart,
size) points, `pairwiseCost` 128 × 128 against SciPy `cdist` (1.06×) and
GW n = 512 against POT (1.00×) only just. The sweep now has 271 points
(the `emd` and `GpuMatmul` rows re-run on f3cb552, every other row from
d56320f), and ot-wasm is faster at 252 of them: those two by 1.69× and
1.30×, and `emd` against SciPy's `linear_sum_assignment` at every size
(1.85× at n = 8, 1.47× at n = 32, 2.7–4.2× from n = 128 to 4096; it was
0.73× and 0.72× at n = 8 and 32 on d56320f), while returning the plan and
an exact certificate of its optimality where SciPy returns the
permutation. Still slower: 19 `GpuMatmul` points (its entry above; on
f3cb552 also its wasm path at n = 128 against NumPy, 0.99×, and the
resident product at n = 8 against torch's device tensors, 0.89×).

- **`emd`: square problems with equal masses (n ≤ 512) are solved as
  assignments first, with an exact certificate.** Shortest augmenting paths
  (Jonker & Volgenant 1987: column reduction, then Dijkstra from each free
  row; wasm SIMD kernels with scalar twins that give the same bits) find
  the assignment, and it is returned only with an exact LP certificate:
  float row potentials, column potentials held exactly as TwoSum pairs, a
  vectorised screen `(C_ij − u_i) − q_j ≥ 16ε (|u_i| + |C_ij|) + 2⁻¹⁰⁷²`
  proven to imply a positive reduced cost, the exact sign (Shewchuk's
  expansions) of any arc it does not pass, with at most `4n + 8`
  corrections of a row potential, and drops of the row potentials along
  the arcs the search left tight so that continuous costs need no exact
  check at all; integer costs below 2⁵¹ take exact bounds (`t ≥ 0`).
  Anything not certified goes to the network simplex as before; `pivots`
  is 0 on the assignment path. Exact as before (tests: brute force over all
  permutations for n ≤ 8, the exact-optimum fixtures, scale invariance,
  clusters far apart, a wrong assignment never certified, every costlier
  trade of two rows refused, the screen against exact signs on 600 000
  arcs at its threshold). Size sweep (Node 24): n = 8 3.51 → 0.47 µs,
  n = 32 23.5 → 4.5 µs, n = 128 391 → 162 µs, n = 512 5.41 → 2.27 ms; the
  simplex above. On eight instances per size from n = 2 to 512 (squared
  distances between random points of the unit square, the sweep's costs)
  every instance is at least 1.31× faster than `linear_sum_assignment`, and
  on Euclidean, uniform, integer and far-apart-cluster costs at n = 4 to 128
  at least 1.09×.
- **new** `ot_core::emd::EmdSolver`: keeps its buffers between solves (no
  allocation once it has the size) and returns the `EmdSparse` it holds.
- **new** `ot_core::emd::emd_sparse` / `EmdSparse`: the plan as its non-zero
  entries (`support`, `mass`); `emd` builds the dense plan from it. The
  simplex reads the flows off its tree arcs (`O(n + m)`) instead of scanning
  `n · m` arcs, and the diagram distances use the sparse plan.
- **wasm API (breaking):** `emd` works in a scratch region of wasm memory
  that the module keeps: `emd_reserve(len)` sizes it and returns its byte
  address, the caller writes `a`, `b` and the costs there, and
  `emd_run(n, m, len, maxPivots)` solves and writes `[cost, pivots, k,
  support (k), mass (k), u (n), v (m)]` after them (the plan's `k` non-zero
  entries; no `n × m` array crosses the boundary) and returns `k`, or −1
  with the message in `emd_error()`. `emd_solve` and `emd_verify` are gone.
  `sinkhorn_solve` returns `[transportCost, dualValue, marginalError,
  iterations, converged, f (n), g (m)]`; the `EmdOutput` and
  `SinkhornOutput` classes are gone (a class with getters cost about 0.7 µs
  a call). Fixed cost of a call (Node, 1 × 1): `emd` 1.30 → 0.14 µs,
  `sinkhorn` 0.98 → 0.80 µs.
- **TypeScript API (breaking):** `emd` returns an `EmdResult`: `cost`,
  `pivots`, the plan's non-zero entries (`support`, flat indices `i·m + j`,
  and `mass`), `u`, `v`, and the dense `plan`, built from them on first
  access. The wrapper keeps one `Float64Array` view of wasm memory for
  `emd` and builds it again when memory growth detaches it (ADR-004
  amended); an output of up to 192 values is copied into a plain array,
  which V8 fills faster than it allocates a typed array. `emdVerify` takes
  any `EmdPlan` (`plan`, `cost`, `u`, `v`).
- The finiteness check of cost matrices runs in four independent lanes (it
  vectorises; the short-circuiting scan did not).
- **Property tests that could fail on valid inputs (tests only; the solvers
  were right).** `unbalanced_mass_is_between_zero_and_min_marginal_mass`
  asserted `Σ P ≤ max(Σa, Σb)`, which KL-unbalanced entropic OT does not
  satisfy: the optimal mass lies in `[M₀ e^{−max C/(ε+2ρ)}, M₀ e^{−min
  C/(ε+2ρ)}]`, `M₀ = (Σa Σb)^{(ε+ρ)/(ε+2ρ)}` (derived in the test, attained
  by constant costs), so with `ρ ≪ ε` and both masses above 1 it exceeds
  both. On the CI case (Σa 1.78, Σb 1.60, ρ = 0.01, ε = 0.1) the mass is
  1.918: POT's `sinkhorn_unbalanced`, a closed form and a 50-digit Newton
  solve give 1.917726280025783942, and the solver gives the same at
  e10e65f, on main (175a977) and now. It is replaced by
  `unbalanced_plan_meets_the_optimality_conditions`: the plan's marginals
  satisfy `P1 = a e^{−f/ρ}`, `Pᵀ1 = b e^{−g/ρ}` to `2 tol (3 + ε/ρ)` (the
  stopping rule's bound, doubled), its mass lies in those bounds widened by
  the measured residual, and the reported mass and cost are the plan's.
  `sinkhorn_plan_is_feasible_and_bounds_emd_from_above` required convergence
  in 50 000 sweeps, which an ill-conditioned problem can miss (a sweep
  contracts by `1 − 1.2e-11` at worst on the case found; POT's plain
  Sinkhorn is still at 2.4e-5 after 50 000 iterations); it now checks what
  holds for any plan (the reported error and cost are the plan's,
  `EMD(a, b) ≤ ⟨P, C⟩ + δ max C` with `δ` the L¹ marginal error, an
  unconverged solve spent its budget) and the tolerance when converged. The
  divergence property asserts Feydy et al.'s theorem (`S_ε ≥ 0` for the
  dual form, checked when the solves converged); the transport-cost form,
  which has no such theorem, is only checked to vanish on the diagonal.
  `PROPTEST_CASES` now overrides the explicit case counts. Measured with
  4 000 cases per property per run: before, 15 of 100 runs failed (14
  unbalanced, 1 Sinkhorn) plus 4 of 25 instrumented runs, about 1.5 % of
  suite runs at the default 400 cases, so about 4.5 % of CI pushes, which
  run the suite three times; after, none of 125 runs (500 000 cases per
  property), none of 10 runs of the CI coverage step and none of the 19
  inputs that had failed.
- **Results leave wasm memory through the `Float64Array` copy constructor**
  (`scripts/build_wasm.sh` rewrites the wasm-bindgen glue's
  `getArrayF64FromWasm0(…).slice()`, and fails if the pattern is missing):
  it allocates without zero-filling, 3.9 instead of 5.6 µs for 128 KB and
  0.6 instead of 1.4 µs for 8 KB in Node 24. **`pairwiseCost`** builds each
  row in a cached buffer and appends it, so the `n · m` output is written
  once (no zero-fill first): 128 × 128, d = 3, 20.1 → 12.5 µs in the sweep
  (SciPy `cdist` 21.2 µs).
- **Gromov–Wasserstein, mixed precision (ADR-011 amended):** after the f32
  phase, `D P D'ᵀ` is computed once in f64 and then updated with f32
  products of the plan's change, added in f64; full f64 products only
  close the iteration (only an f64 step ends it, so the fixed point is the
  exact iteration's). The inner Sinkhorn now runs to a tenth of the last
  outer step (`1e-12` to `1e-4`) instead of always `1e-12`. Outer iteration
  counts unchanged (one closing f64 step more); plan within 1.2e-7 in L1 of
  the all-f64 run on the sweep inputs. Sweep: n = 8 1.55 → 0.155 ms, 128
  61.8 → 44.2 ms, 256 264 → 204 ms, 512 3232 → 2532 ms (POT 143, 136, 377,
  3288 ms).

Second speed pass (2026-10-05), against the Python counterparts measured by
`benchmarks/python_comparison` (matched accuracy, single-threaded Python; see
its `RESULTS.md`): ot-wasm is now faster in 89 of 92 pairings (was 69 of 84);
the three others are `GpuMatmul` against Apple's MPS through torch. Backward compatibility was not kept: defaults, iteration
paths, one wasm method code and one random stream change, as listed. MSRV
stays 1.85; wasm 239 KB (was 198 KB).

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
- **Fix (exactness of `emd` and the diagram matching at any cost scale and
  cluster placement; ADR-012).** Found with the new `verify` and confirmed
  against exact optima (integer min-cost flow): Euclidean costs × 1e-150
  (n = 100–250) came back 1.9–315 % above the optimum, because the
  artificial cost `(max C + 1)(n + m + 1)` was absolute, so costs below its
  rounding vanished from the potentials, the main phase stopped early and
  the exact phase's cap of `4 (n + m)` pivots ended it; two clusters 10⁶
  apart at `q = 3` (n = 160) came back 18 % above, the main phase's
  tolerance `1e-12 · max C` (≈ 3·10⁶) exceeding every cost inside the
  clusters, with the same cap (raising the cap made both exact); weighted clusters 10³ apart at `q = 3` came back
  2.3e-7 above, potentials near 10⁹ hiding smaller improvements from the
  exact phase, which priced with them; and with clusters of different sizes
  (24 of 120 units crossing 10⁶ at `q = 3`) 45 rows of the plan were off
  the optimum at the right total. Now the solver has no constant with the
  dimension of a cost and no pivot cap. It starts from a feasible forest
  (greedy by rows; diagrams: every point to the other side's diagonal) whose
  trees hang from the root by zero-cost, zero-flow arcs, so there is no
  big-M and separate trees keep separate potentials. Masses are integers:
  whole multiples of the smallest mass when they are (uniform masses: 1
  each, so the plan holds exactly the given masses), otherwise rounded on a
  `2^-K` grid with `Σa · 2^K < 2⁵²` (each mass moves by at most
  `2⁻⁵² Σa`). An arc enters only if its reduced cost, summed over its cycle
  from the cycle's own costs with error-free sums, is certainly negative;
  potentials only guide the search, and a full pass with double-double
  potentials checks every arc before the solve ends (after a full pass that
  finds an improvement, the search prices with double-double potentials).
  Termination: strongly feasible trees and Cunningham's leaving rule, exact
  with integer flows (module notes of `emd.rs`). The returned duals are
  fresh potentials, and the largest feasible ones for massless rows and
  columns. **API:** `EmdOptions::rel_tol` is removed (nothing to set);
  `OtError::Infeasible` is no longer returned. Tests first: fixture
  `emd_exact.json` (9 cases, exact optima from
  `scripts/gen_exact_fixtures.py`, networkx on integers) in Rust and Node;
  property test `emd_is_scale_invariant` (k = 10⁻¹⁵⁰ … 10¹⁵⁰: the same plan
  at cost `k · cost`; with integer costs, which tie, the rounding of `kC`
  can make one optimal plan strictly better, so there the plan must be
  optimal for `kC` at the same cost); `W_q` of every GUDHI fixture case
  scaled by 10^±60 and with a shifted copy 10³ or 10⁶ away (these passed
  before too); unit tests for the integer masses, tiny and subnormal masses,
  the full pass and set-aside arcs; strong feasibility is checked after
  every pivot in tests. Speed (wasm, alternating builds in one session,
  minimum of 7 rounds, before → after): emd n = 1024 22.6 → 21.0 ms,
  n = 2048 105.5 → 97.6 ms; diagramWasserstein 200 points 0.54 → 0.49 ms
  (q = 2), 0.45 → 0.38 ms (q = 1); 1000 noisy 17.3 → 15.8, 16.1 → 14.0 ms;
  1000 independent 19.5 → 16.4, 17.7 → 17.0 ms. Inputs whose potentials
  dwarf their costs pay for exactness: the crossing clusters at n = 1000 take
  98 ms natively, against 26 ms for the same points without the shift.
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

## 0.1.0 (2026-09-14; internal, not published)

First milestone. Rust core, wasm bindings, WebGPU Sinkhorn.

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

## Internal API change notes (2026-10-10)

The text of `docs/MIGRATION-0.2.md`, removed before the first public release
(0.1 was never published). The entry "The public API of the 2026-10
review" above refers to it.

Version 0.2.0 renames the package and changes the API in one step, with no
aliases: every 0.1 name below is gone. The decisions behind it are the API
review of 2026-10 (rows s1–s5, g1–g14, u1–u4, o1–o9, p1–p5).

Four changes return a different value without throwing, so check them
first:

- `pairwiseCost` with `metric: "minkowski"` returns the Minkowski distance
  `|x − y|_p = (Σ_k |x_k − y_k|^p)^(1/p)`, as SciPy's `cdist` and POT's
  `ot.dist` do; 0.1 returned its p-th power under that name. For the `W_p`
  ground cost (the 0.1 value), raise the entries to `p`.
- `wasserstein1d` uses `p = 1` when `p` is omitted (it was 2). Pass `p: 2`
  to keep the old result.
- `emdVerify` returns `{ ok, reason }` (it returned `""` for a valid
  certificate). `if (emdVerify(…))` was true when the check failed; an
  object is always truthy, so test `.ok`.
- `sinkhorn`'s `converged` is true exactly when the reported
  `marginalError` is finite and at most `tol`; in 0.1 it said whether the
  in-loop stopping rule fired, which could be true with `marginalError`
  above `tol` or `NaN`. A failed check continues within `maxIter`, so at
  `tol: 0` or near the rounding level of the residual a run can now use the
  whole budget and return `converged: false`. `sinkhornDivergence` follows
  its three solves, and its `marginalError` is `NaN` when one of theirs is.

`gromovWasserstein` takes the two structure matrices first, then the two
weight vectors (POT's order): a call in the 0.1 order fails the length
check (`C1: expected length …`) unless n = m².

### Table

| 0.1 | 0.2 |
|---|---|
| **Package and loading** | |
| `import … from "ot-wasm"` | `import … from "@topolab/ot-wasm"` |
| `import { GpuSinkhorn } from "ot-wasm/gpu"` | `import { GpuSinkhorn } from "@topolab/ot-wasm"` |
| `import { GpuMatmul, GpuMatrix } from "ot-wasm/experimental"` | `import { GpuMatmul, GpuMatrix } from "@topolab/ot-wasm/experimental"` |
| `ot-wasm/pkg/ot_wasm_bg.wasm` (copied or imported by path) | `@topolab/ot-wasm/ot.wasm` |
| `ot-wasm/pkg/ot_wasm.js` and its exports (`sinkhorn_solve`, `emd_run`, …) | not exported; use the functions below |
| `await initOt()` | `await load()` |
| `await initOt(url)`, `initOt(bytes)`, `initOt(module)`, `initOt({ module_or_path })` | `await load(url)`, `load(bytes)`, `load(module)` |
| (none) | `unload()`, `isLoaded()` |
| `version()` (worked before `initOt`) | `version()` after `load()`; it throws before |
| `randomDirections(…)`, `emdVerify(…)` (TypeScript; worked before `initOt`) | after `load()` (Rust since 2026-10-15); they throw before |
| **Point clouds and costs** | |
| flat `x` with a separate `d` | `{ coords: Float64Array, d }`; `pointCloud(rows)` converts nested arrays |
| `pairwiseCost(x, y, d)` | `pairwiseCost({ coords: x, d }, { coords: y, d })` |
| `pairwiseCost(x, y, d, metric, p)` | `pairwiseCost({ coords: x, d }, { coords: y, d }, { metric, p })` |
| `pairwiseCost(x, y, d, "minkowski", p)`: `\|x − y\|_p^p`, the p-th power of the Minkowski distance | `pairwiseCost(…, { metric: "minkowski", p })`: the Minkowski distance `\|x − y\|_p` itself (SciPy's `cdist`, POT's `ot.dist`); the 0.1 value is `.map((v) => v ** p)` of it |
| **Entropic OT** | |
| `sinkhorn(a, b, cost, opts).transportCost` | `sinkhorn(a, b, M, opts).cost` |
| `opts.epsilonScaling` negative, NaN or ≥ 1 (no scaling, or an error for ≥ 1) | `RangeError`; pass `0` for no scaling |
| `sinkhornPlan(a, b, cost, f, g, reg)` | `sinkhornPlan(a, b, M, f, g, reg)` (same positions) |
| `sinkhornDivergence(a, b, cXY, cXX, cYY, opts)` | `sinkhornDivergence(a, b, MXY, MXX, MYY, opts)` (same positions) |
| `.otXY`, `.otXX`, `.otYY` of the divergence | `.costXY`, `.costXX`, `.costYY` |
| `method`, `overrelaxation` in the divergence's options (ignored) | not in `EntropicOptions` (still ignored at run time) |
| `sinkhornUnbalanced(a, b, cost, opts).transportCost` | `sinkhornUnbalanced(a, b, M, opts).cost` |
| `method`, `overrelaxation` in the unbalanced options (ignored) | not in `UnbalancedOptions` (still ignored at run time) |
| **Exact OT** | |
| `emd(a, b, cost)` | `emd(a, b, M)` |
| `emd(a, b, cost, maxPivots)` | `emd(a, b, M, { maxPivots })` |
| `EmdResult`, a class whose `support`, `mass`, `u`, `v`, `plan` were getters (a spread or `postMessage` kept only `cost` and `pivots`) | a plain object: a spread, `structuredClone` and `postMessage` keep every field |
| `emdVerify(a, b, cost, r) === ""` | `emdVerify(a, b, M, r).ok` |
| `emdVerify(a, b, cost, r)` (the violated condition) | `emdVerify(a, b, M, r).reason` |
| `emdVerify(a, b, cost, r, tol)` | `emdVerify(a, b, M, r, { tol })` |
| `emdVerify` with invalid weights, unequal masses or a bad `tol`: a violation string | `RangeError` naming the argument |
| `emdVerify` on a result without `plan`, `u` or `v`: a violation string | `TypeError` |
| **One-dimensional and sliced** | |
| `wasserstein1d(x, y, a, b)` (p = 2) | `wasserstein1d(x, y, { a, b, p: 2 })` |
| `wasserstein1d(x, y, a, b, p)` | `wasserstein1d(x, y, { a, b, p })`; omitted `a`, `b` are uniform |
| `slicedWasserstein(x, y, d, a, b, projections)` | `slicedWasserstein({ coords: x, d }, { coords: y, d }, { a, b, projections })` |
| `slicedWasserstein(x, y, d, a, b, projections, p)` | `slicedWasserstein({ coords: x, d }, { coords: y, d }, { a, b, projections, p })` |
| `randomDirections(l, d)` | `randomDirections(count, d)` |
| `randomDirections(l, d, seed)` | `randomDirections(count, d, { seed })` |
| **Barycenters and Gromov–Wasserstein** | |
| `barycenter(hists, n, cost, weights, opts)` | `barycenter(hists, n, M, weights, opts)` (same positions) |
| `gromovWasserstein(d1, p, d2, q, opts)` | `gromovWasserstein(C1, C2, a, b, opts)` (`C1 = d1`, `C2 = d2`, `a = p`, `b = q`) |
| `.gwDist` of the Gromov–Wasserstein result | `.cost` |
| **Persistence diagrams** | |
| `diagramWasserstein(dgm1, dgm2)` (order 1) | `diagramWasserstein(D, E, { order: 1 })`: `order` is required |
| `diagramWasserstein(dgm1, dgm2, { order, internalP })` | `diagramWasserstein(D, E, { order, internalP })` |
| `diagramBottleneck(dgm1, dgm2)` | `diagramBottleneck(D, E)` |
| **WebGPU** | |
| `solver.solve({ x, y, d, a, b }, opts)` | `solver.solve({ x: { coords: x, d }, y: { coords: y, d }, a, b }, opts)` |
| `solve` option `reach` | `regM` (the same ρ as `sinkhornUnbalanced`'s `regM`, POT's `reg_m`) |
| `.transportCost` of the GPU result | `.cost` |
| `GpuMatmul.release()` (the instance stayed usable) | `GpuMatmul.dispose()` or `using`; later calls throw, and a device that `create` made is destroyed |
| `GpuMatrix.destroy()` | `GpuMatrix.dispose()` or `using` |
| **Errors** | |
| every failure an `Error` | `TypeError` (wrong type), `RangeError` (out of range), `Error` (inside the engine, or before `load`) |
| `invalid parameter maxIter (max_iter)=1.5` | `maxIter must be an integer from 0 to 4294967295, got 1.5` |
| engine names in messages: `cost`, `reg_m`, `max_iter`, `epsilon_scaling`, `dgm1`, `dgm2`, `internal_p`, `p`/`q` (GW weights), `initial_plan` | the API's: `M`, `regM`, `maxIter`, `epsilonScaling`, `D`, `E`, `internalP`, `a`/`b`, `initialPlan` |
| **Types** | |
| `SinkhornResult.transportCost`, `UnbalancedResult.transportCost`, `GpuSinkhornResult.transportCost` | `.cost` |
| `SinkhornDivergenceResult.otXY`, `.otXX`, `.otYY` | `.costXY`, `.costXX`, `.costYY` |
| `GromovResult.gwDist` | `GromovResult.cost` |
| `SinkhornResult.converged`: the in-loop stopping rule fired | true exactly when the reported `marginalError` is finite and at most `tol` |
| `GpuSinkhornProblem.d` | `x.d` and `y.d` |
| `GpuSinkhornOptions.reach` | `GpuSinkhornOptions.regM` |
| options typed inline (`SinkhornOptions & { regM }`, `{ reg; maxIter?; … }`) | `UnbalancedOptions`, `EntropicOptions`, `EmdOptions`, `EmdVerifyOptions`, `Wasserstein1dOptions`, `SlicedWassersteinOptions`, `RandomDirectionsOptions`, `BarycenterOptions`, `GromovOptions`, `DiagramWassersteinOptions`, `PairwiseCostOptions` |

### Apps

Apps that copied `pkg/ot_wasm_bg.wasm` into their public folder copy
`node_modules/@topolab/ot-wasm/pkg/ot_wasm_bg.wasm` resolved through the
`./ot.wasm` export instead (in Node: `import.meta.resolve("@topolab/ot-wasm/ot.wasm")`),
or let the bundler resolve `load()`'s default `new URL("ot_wasm_bg.wasm",
import.meta.url)`. Workers that read `emd` results field by field can post
the result whole.

## Memory-error notes (2026-10-18)

`docs/MIGRATION-0.3.md` ("Unreleased 0.3 memory-error migration") was
removed before the first public release. Apart from its first section, which
said to catch `error.code === 'TOO_LARGE'` and import `CapacityError` and
`CapacityDetails`, its text was the same as WASM_HONESTY.md's sections
"WebAssembly allocation failure and recovery" and "Checked WebAssembly
capacity overflow", where it stays.
