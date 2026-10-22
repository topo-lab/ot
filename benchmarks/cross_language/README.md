# Cross-language comparison

> **Status.** An in-repo measurement, made before the pipeline benchmark's rule of comparing with the fastest
> measured configuration of every other package, and not independently reviewed. It is history, not a current
> claim: the reviewed results are the pipeline benchmark report's Stage S and Stage M, summarised in the README
> (Speed). The ratios below compare with the competitor's settings of the day, which were not always its fastest.

This is a **sampled** comparison, not a rerun of every public export or every
intermediate size in the Python sweep. `REPORT.md` is generated from
`results/cross-language.json`; every excluded check remains in the JSON.
Ratios are comparator median / Topolab median; above one favors Topolab.

## Layers and coverage

* Native external C++: GUDHI Rips, alpha, Delaunay–Čech and witness builders,
  explicit persistence, 2D/3D cubical persistence and bottleneck; original
  Ripser; CubicalRipser T/V; Hera bottleneck and Wasserstein; Dionysus zigzag;
  PHAT twist reduction; POT EMD core and LEMON network simplex.
* Topolab native: the pinned Rust cores, and C++ geometry headers with
  the same vendored Geogram source. The wasm build comes from a fresh clone.
* Other languages: Julia Ripserer, PersistenceDiagrams and OptimalTransport;
  R TDA, TDAstats and transport; Rust lophat's serial reducer; npm TopoJS and
  ruvector-math-wasm. An installed package is not necessarily a verified row.
* GPU capability/accuracy evidence is separate in `GPU.md` (OT harness).

Candidate search found [lophat](https://github.com/tomchaplin/lophat), a Rust
reducer for arbitrary filtered chain complexes. Its own README labels it beta,
with an unfixed API and limited tests; we do **not** call it a mature substitute
for specialized Rips/cubical packages. Its serial reducer passes this sample.
The npm candidates are `@manohar_maharshi/topojs` 1.2.0 (pure JS persistence)
and `ruvector-math-wasm` 0.1.32 (wasm OT); these are measured packages, not a
claim of an exhaustive npm survey. Package metadata identifies both as MIT.

Three sizes per implemented function come from the original sweep generators.
The manifest and input SHA-256 values identify the actual data. Diagram-distance
inputs in TDA remove the dimension column, matching the original sweep's
all-dimensions distance variant. Zigzag records retain the exact original
operations and use operation indices. No input is regenerated inside a timer.

## Reproduce on Apple Silicon

Start in a scratch directory, with Node 24, Rust 1.98.1, CMake and the existing
Emscripten 4.0.15 toolchain and wasm-opt 132 available. The measurements used
132 from the existing tool installation; OT CI separately pins 123. Put 132 on
PATH for a matching benchmark rebuild (install it under the isolated env if needed). This does not install Homebrew packages or
edit profiles. Source checkouts in `versions.json` are pinned. Conda/R dependency
resolution can drift; `environment.json`, the Julia manifest and npm lock record
this run. `python3` for the venv must support the pinned wheels (this run: 3.10).

```bash
export CROSS_ENV="$PWD/env"
export TDA_HARNESS="<tda-worktree>/benchmarks/cross_language"
export OT_HARNESS="<ot-worktree>/benchmarks/cross_language"
export PATH="$HOME/.nvm/versions/node/v24.4.0/bin:$HOME/.cargo/bin:$PATH"
export npm_config_cache="$CROSS_ENV/cache/npm" PIP_CACHE_DIR="$CROSS_ENV/cache/pip"
export XDG_CACHE_HOME="$CROSS_ENV/cache" TMPDIR="$CROSS_ENV/tmp"
mkdir -p "$TMPDIR"
python3 "$TDA_HARNESS/install.py" --env "$CROSS_ENV"
source "$HOME/emsdk/emsdk_env.sh"
export PATH="$CROSS_ENV/binaryen-version_132/bin:$PATH"
(cd "$CROSS_ENV/tda-build" && npm ci && npm run build)
(cd "$CROSS_ENV/ot-build" && scripts/build_wasm.sh && npm ci --prefix packages/ot-wasm && npm run build:ts --prefix packages/ot-wasm)
python3 "$TDA_HARNESS/build.py" --env "$CROSS_ENV" --tda-harness "$TDA_HARNESS" --ot-harness "$OT_HARNESS"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 VECLIB_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 JULIA_NUM_THREADS=1
"$CROSS_ENV/python/bin/python" "$CROSS_ENV/tda-build/benchmarks/python_comparison/gen_inputs.py"
"$CROSS_ENV/python/bin/python" "$CROSS_ENV/ot-build/benchmarks/python_comparison/gen_sweep.py"
# Run sequentially, with no concurrent builds or other heavy work.
"$CROSS_ENV/python/bin/python" "$TDA_HARNESS/run.py" --env "$CROSS_ENV" --repo "$CROSS_ENV/tda-build" --kind tda --extra --label cross-language
"$CROSS_ENV/python/bin/python" "$OT_HARNESS/run.py" --env "$CROSS_ENV" --repo "$CROSS_ENV/ot-build" --kind ot --extra --label cross-language
python3 "$TDA_HARNESS/report.py"
python3 "$OT_HARNESS/report.py"
```

`--only` accepts a regular expression; `--smoke` verifies outputs without
publishing timings or waiting for low load. Smoke files are not benchmark evidence.
The runner waits up to 30 minutes for load <6 **before each function/size group**,
records `uptime`, and flags groups run after a timeout. Workers are persistent
within a group. Input parsing, file IO, result checks and canonical comparison sorting are outside
timers. Ordering performed by the measured API itself remains inside.
Warmup is at least 200 ms, followed by seven alternating rounds. Short calls
are batched to approximately 25 ms. Calls above about 10 s are excluded.
Julia compiles on tiny inputs of matching types before signalling readiness; startup and precompile
are outside timers. Process timeouts terminate only harness-owned workers.

## Boundaries and interpretation

* Native output materialization is included; public wasm API validation,
  copies and output marshalling are included. The wasm/native ratio is this
  combined boundary/build cost, **not an isolated instruction-level wasm tax**.
* C++ uses `-O3 -DNDEBUG -ffp-contract=off`, default target CPU; Rust release
  uses thin LTO, one codegen unit, default CPU. Wasm uses the release scripts.
  No general causal SIMD claim follows from these measurements. EMD is a documented
  exception in source structure: the assignment search explicitly selects wasm SIMD
  loops and scalar loops on native targets. Both measured paths reuse EmdSolver
  scratch and materialize the dense plan; this is not equal machine code.
* GUDHI uses its fast kernel (Epick_d), all persistence is F2. Rips uses the
  sweep's diameter cutoff and computes H0/H1. PHAT and lophat take boundary matrices: facet lookup and initial column
  construction are outside the timer; cloning their mutable matrix and reduction
  are inside. Topolab's public API takes vertices and builds facets inside.
  This API/input-representation difference is not an algorithm-only comparison.
* Original Ripser uses f32. Its four stream output sites are replaced with a
  vector collector in the isolated source copy. Function-static enumerators
  keep references to the first engine; the adapter resets their caches once
  per call while retaining intra-call reuse. No reduction algorithm is changed.
  This necessary instrumentation and its overhead are a limitation.
* CubicalRipser explicitly uses one thread. lophat uses SerialAlgorithm.
  Julia BLAS and R transport are explicitly single-threaded. Environment
  variables cannot guarantee zero V8/Julia runtime helper threads.
* Sinkhorn includes dense-plan materialization on all sides, reg=0.05,
  maxIter=100000, requested tolerance 1e-9. Ranking requires both marginal L1
  error <=1e-6 and transport-cost agreement <=1e-6 absolute (unit-scale costs).
  Hera Wasserstein uses order=2, internal L-infinity and delta=1e-6; it is
  approximate, whereas Topolab's diagram transport is exact.
* Geometry requires identical simplex sets and values within atol=1e-10,
  rtol=1e-9. Ripser and the R Rips adapters allow 2e-6; accepted R TDA values differed
  by at most 2.23e-16 after essential-bar censoring. Other diagrams/distances allow 1e-10
  absolute and relative (Hera W2: 1e-6). R TDA explicitly replaces infinite deaths by `maxscale` ([source](https://github.com/cran/TDA/blob/master/R/ripsDiag.R));
  its check censors the reference at that same cutoff. No bars are dropped.
  TDAstats omits essential bars and remains excluded from full-diagram rankings. Failures are excluded, not counted as wins.
* Correctness gates run before and after repeated calls. Only checked medians
  contribute ratios. Remaining speed differences are unexplained unless the
  report states specific evidence. Earlier Python sweep times are never mixed in.
* All external libraries retain their own licences in the isolated source trees.
  No GPL/LGPL/AGPL implementation source is copied into either repository;
  the committed C++ files are drivers. FZZ and fzzpy are not used.

Unmeasured exports include landscapes/images, representatives, k-fold cover,
volume-optimal cycles, ellipsoid/wing/box/ladder/Mapper operations, full unthresholded
Rips and additional homology dimensions; alpha/Čech pipeline persistence; OT
barycenters, unbalanced/Gromov/sliced/divergence and matrix products. There are no
claims about these functions, mobile/browser runtimes or other machines.
