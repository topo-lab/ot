# OT software survey: licenses and portability to WebAssembly

Survey date 2026-09-14. Outcome: we ported nothing; every solver in `crates/ot-core` is original Rust written from the primary papers, with POT (MIT) used only as a test oracle via `scripts/gen_fixtures.py`. See `DECISIONS.md`.

Every license below was checked against the actual LICENSE file or source header (via raw GitHub / GitHub API) unless marked otherwise. "Commercial OK" is a license reading, not legal advice.

## Summary table

| # | Candidate | License (verified) | Commercial OK | Lang | Wasm portability | Last activity | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | POT `ot/lp/network_simplex_simple.h` (Bonneel, from LEMON) | Header: LEMON/EGRES notice pointing to LEMON LICENSE = BSL-1.0; distributed inside POT under MIT | Yes | C++ | Excellent: 2 headers + 1 wrapper, std-lib only (OpenMP optional) | POT pushed 2026-09-09 | PORT |
| 2 | nbonneel/network_simplex (standalone) | No LICENSE file; header carries same LEMON/BSL notice; README asks citation | Yes for LEMON-derived parts (BSL-1.0); Bonneel's own edits have no explicit grant | C++ | Excellent (needs `<omp.h>` removed) | Pushed 2020-04-25 | PORT via the POT copy (MIT-distributed) rather than this repo |
| 3 | LEMON | BSL-1.0 (verified on mirror; official site is behind a bot-wall) | Yes | C++ | Fine (header-heavy) but you only need the simplex | 1.3.1 (2014) | REFERENCE-ONLY (Bonneel's is the trimmed version) |
| 4 | FastEMD (Pele & Werman) | BSD-3-Clause (`src/LICENSE.txt` + header in `emd_hat.hpp`, (c) 2009-2012 Ofir Pele); `deltaE2000.hpp` excluded | Yes | C++ (header-only) + MATLAB/Java | Good: own min-cost-flow in headers; LEMON variant optional | Pushed 2025-05-19 | PORT |
| 5 | GeomLoss | MIT (`LICENSE.txt`) | Yes | Python/PyTorch + KeOps | Poor: torch tensors + KeOps codegen | Pushed 2026-05-12 | REIMPLEMENT-FROM-PAPER (license fine, code not portable) |
| 6 | KeOps | MIT (`licence.txt`) | Yes | C++/CUDA codegen, Python | None (JIT compiles CUDA/C++) | Pushed 2026-07-17 | REFERENCE-ONLY |
| 7 | OTT-JAX | Apache-2.0 | Yes | Python/JAX | None (JAX) | Pushed 2026-09-03 | REFERENCE-ONLY |
| 8 | Geogram + exploragram OT (Lévy) | BSD-3-Clause (geogram LICENSE; exploragram LICENSE (c) 2023 B. Lévy; OT header "(c) 2000-2022 Inria", BSD-3) | Yes | C++ | Heavy (geogram Delaunay/RVD, OpenNL, HLBFGS) but geogram already ships Emscripten builds | geogram 2026-09-13; exploragram 2026-04-21 | PORT (heavy) or reimplement 2D case |
| 9 | Hera (Kerber/Morozov/Nigmetov) | GPL-3.0 overall, but `common`, `bottleneck`, `wasserstein` dirs BSD-3-Clause (`license.txt`); PHAT/matching distance is GPL | Yes for the BSD-3 dirs | C++14 header-only | Good; Boost headers, TBB (check optional) | Pushed 2026-04-17 | PORT (BSD-3 dirs only) |
| 10a | rust-optimal-transport (kachark) | MIT | Yes | Rust + C++ via `cxx` | Medium: EMD is Bonneel's C++ through cxx | Pushed 2024-03-31 | REFERENCE-ONLY |
| 10b | lattice-transport (ohdearquant) | MIT OR Apache-2.0 | Yes | Pure Rust, no BLAS | Excellent (rayon optional) | v0.9.0 2026-08-10, "unstable" | PORT |
| 10c | ruvector-math / ruvector-math-wasm (ruvnet) | MIT | Yes | Rust + wasm-bindgen | Already wasm; but lives in an 880 MB monorepo, nalgebra dep, 23 downloads | 2026-09-12 | PORT (lift the crate) / REFERENCE |
| 10d | rbp-transport (robopoker) | MIT | Yes | Rust | Fine | 1.0.0 2026-02-12 | REFERENCE-ONLY |
| 10e | optimal-transport (wplohrmann) | MIT (repo); crate metadata "non-standard" | Unclear | Rust | 138 LOC | 2020-09 | REFERENCE-ONLY |
| 11a | transport (R, Schuhmacher) | GPL-2 \| GPL-3 | No | R + C/C++ | n/a | 0.15-4, 2024-09-16 | REIMPLEMENT-FROM-PAPER |
| 11b | MultiScaleOT (Schmitzer) | BSD-3-Clause (docs license page; older `optimal-transport/v0.2.0/LICENSE` also BSD-3). No LICENSE file in the GitHub repo root | Yes (with the caveat) | C++ + pybind11 | Medium; ShortCut LP path wants CPLEX/LEMON, SparseSinkhorn path is plain C++ | Pushed 2025-03-06 | PORT (SparseSinkhorn) |
| 11c | OTGroupGoe/DomainDecomposition | No license | Unclear | C++ | Medium | Pushed 2024-10-30 | REFERENCE-ONLY |
| 11d | CO-Optimal Transport (ievred/COOT) | MIT; also in POT (MIT) | Yes | Python | n/a | 2020-10-26 | REIMPLEMENT-FROM-PAPER (trivial: alternating Sinkhorn/EMD) |
| 11e | otmap (Nader & Guennebaud) | Core GPL-3, utils MPL-2.0 | No | C++ | n/a | 2020-02-04 | REIMPLEMENT-FROM-PAPER |
| 11f | thaler-lab/Wasserstein (Komiske) | GPL-3.0-only (bundles POT MIT + Boost histogram BSL) | No | C++/SWIG | n/a | 2026-03-09 | skip (it's Bonneel's simplex under GPL wrapper) |
| 11g | gpeyre/SinkhornAutoDiff | No license | Unclear | Python | n/a | 2018 | REFERENCE-ONLY |
| 12 | OT-in-wasm / JS: only `ruvector-math-wasm` found; no `sinkhorn.js`, no npm OT package, no WebGPU Sinkhorn | | | | | | Greenfield |
| 13 | WebGPU matrix libs: webgpu-blas (MIT, sgemm only, pushed 2024-08-29); gpu.js (MIT, WebGPU/WGSL backend, pushed 2026-08-05); wgpu-matrix (MIT, 3D math, not BLAS) | MIT | Yes | JS/TS | n/a | | usable, thin |
| 14 | CUDA/JAX refs: OTT-JAX, FastSinkhorn (arXiv 2605.00837), FlashSinkhorn (arXiv 2602.03067), CudaOT | various | | | | | REFERENCE-ONLY |
| extra | OptimalTransport.jl (MIT, pushed 2026-06-12); UnbalancedOptimalTransport.jl (MIT, dependency-free) | MIT | Yes | Julia | n/a | | REFERENCE-ONLY (clean readable reference for unbalanced Sinkhorn divergences) |
| extra | SemiDiscreteOT (deal.II) | LGPL-3.0 | Risky for a wasm bundle (relinking clause) | C++ | Very heavy (deal.II, VTK, MPI) | 2026-02-09 | REFERENCE-ONLY |
| extra | pysdot / sdot (Mérigot, Leclerc) | No license in repo metadata (setup.py classifier claims MIT) | Unclear | C++/Python | | 2025-07-30 | REFERENCE-ONLY until clarified |
| extra | Rubner `emd.c` (1998) | Repackaged as MIT in CRAN `emdist`; original header has no grant | Unclear | C | tiny | 1998 | REFERENCE-ONLY |

## Per-candidate detail

### 1. POT network simplex (`ot/lp/network_simplex_simple.h`)
- URL: https://github.com/PythonOT/POT (file: https://raw.githubusercontent.com/PythonOT/POT/master/ot/lp/network_simplex_simple.h)
- License: POT root LICENSE = MIT (https://github.com/PythonOT/POT/blob/master/LICENSE). The C++ header carries no MIT text; its header reads verbatim: "This file has been adapted by Nicolas Bonneel (2013), from network_simplex.h from LEMON ... Original file Copyright Notice: Copyright (C) 2003-2010 Egervary Jeno Kombinatorikus Optimalizalasi Kutatocsoport ... Permission to use, modify and distribute this software is granted provided that this copyright notice appears in all copies. For precise terms see the accompanying LICENSE file." That LICENSE is LEMON's Boost Software License 1.0. POT does not ship LEMON's LICENSE in `ot/lp/` (directory listing: EMD.h, EMD_wrapper.cpp, core.h, full_bipartitegraph.h, full_bipartitegraph_omp.h, network_simplex_simple.h, sparse_bipartitegraph.h, plus .py/.pyx). Effective terms: BSL-1.0 for the LEMON-derived body, MIT for Bonneel/Rolet/POT modifications as distributed by POT. Both permissive.
- BSL-1.0 detail that matters for wasm: notice retention is required in source copies but explicitly waived for "machine-executable object code". Keep the header text in your source tree and you're compliant.
- `EMD.h` header (Antoine Rolet 2014): "Please give relevant credit to the original author (Nicolas Bonneel) if you use this code for a publication." A request, not a license condition.
- Algorithms: primal network simplex on a full bipartite graph (block search pivot), plus `EMD_wrap_sparse` and `EMD_wrap_lazy` (cost computed on the fly for sq-Euclidean / Euclidean / Manhattan). Exact EMD / W_p.
- Papers: Bonneel, van de Panne, Paris, Heidrich, "Displacement Interpolation Using Lagrangian Mass Transport", SIGGRAPH Asia 2011; LEMON (Dezső, Jüttner, Kovács 2011); Kelly & O'Neill network simplex.
- Size: single header (~700 to 2000 lines depending on version) + `full_bipartitegraph.h` (~200) + `EMD_wrapper.cpp` (~300). No deps beyond std lib; the `_omp` variant needs OpenMP, the plain one doesn't.
- Activity: POT 0.9.7 (July 2026), pushed 2026-09-09.
- Verdict: PORT. Cleanest exact-EMD kernel available; Emscripten-trivial.

### 2. nbonneel/network_simplex
- URL: https://github.com/nbonneel/network_simplex
- License: no LICENSE file (GitHub API license = null). Header identical LEMON notice; revisions: OpenMP 2015, Rolet robustness trick 2017, 64-bit ints + LEMON algo update + sparse flow 2018. README: "If you use this code for your publications, please acknowledge LEMON and cite" BPPH11.
- Commercial: LEMON-derived parts BSL-1.0 = yes; Bonneel's own additions have no explicit grant (the header says "see the accompanying LICENSE file", which is absent). Practically the same code is redistributed by POT under MIT, so take it from POT.
- Size ~640 lines + `full_bipartitegraph.h`; `#include <omp.h>` unconditional here; strip.
- Activity: pushed 2020-04-25. 63 stars.
- Verdict: PORT via POT copy; REFERENCE for the 2018 bugfix notes.

### 3. LEMON
- URL: https://lemon.cs.elte.hu/ (site currently fronted by an Anubis bot-wall; not fetchable). License text verified on a GitHub mirror of 1.2.1: https://raw.githubusercontent.com/bekaus/lemon-1.2.1/master/LICENSE = Boost Software License 1.0 (also stated on https://en.wikipedia.org/wiki/LEMON_(C%2B%2B_library)). 1.3.1 uses the same license.
- Algorithms: network simplex, cost scaling, capacity scaling, cycle canceling min-cost flow; not OT-specific.
- Verdict: REFERENCE-ONLY (you want Bonneel's OT-specialized trim).

### 4. FastEMD
- URL: https://github.com/ofirpele/FastEMD (Pele's HUJI page is dead, 404)
- License: `src/LICENSE.txt` = BSD-3-Clause, and `src/emd_hat.hpp` ends with the same verbatim BSD-3 text "Copyright (c) 2009-2012, Ofir Pele ... Neither the name of the The Hebrew University of Jerusalem nor the names of its contributors may be used to endorse...". `deltaE2000.hpp` is carved out (derived from Sharma's MATLAB code). Commercial: yes.
- Algorithms: EMD-hat with thresholded ground distance (`emd_hat`, `emd_hat_gd_metric`), own min-cost-flow (`min_cost_flow.hpp`, `flow_utils.hpp`), optional LEMON-backed `lemon_thresholded_emd.hpp`.
- Papers: Pele & Werman ECCV 2008 ("A Linear Time Histogram Metric for Improved SIFT Matching"); ICCV 2009 ("Fast and Robust Earth Mover's Distances").
- Size: ~8 headers, a few thousand lines; repo is 28 MB because of MATLAB binaries. Header-only C++, no deps for the non-LEMON path.
- Activity: pushed 2025-05-19 (v4, July 2023 content). Related: tillhainbach/FastEMD fork (BSD-3, OpenCV, no flow output); wmayner/pyemd (MIT wrapper; v1.x now defaults to POT backend).
- Verdict: PORT. Only worth it if you need thresholded-ground-distance EMD on histograms; otherwise the POT simplex covers it.

### 5. GeomLoss
- URL: https://github.com/jeanfeydy/geomloss ; docs https://www.kernel-operations.io/geomloss/
- License: MIT (`LICENSE.txt`, GitHub API spdx MIT). Docs say explicitly "permissive MIT license" for academic and commercial use.
- Algorithms: debiased Sinkhorn divergence S_ε; backends `tensorized` (<5k points), `online` (KeOps, linear memory), `multiscale` (octree/coarse-to-fine, ≤3D); ε-scaling annealing with kernel truncation; unbalanced via `reach`; kernel MMD (gaussian/laplacian/energy); Hausdorff divergence.
- Papers: Feydy et al., "Interpolating between OT and MMD using Sinkhorn Divergences", AISTATS 2019; Feydy PhD thesis 2020 (multiscale details); Schmitzer 2019 (stabilized scaling); Chizat et al. 2018 (unbalanced).
- Size: 946 KB repo, Python. Deps: PyTorch, PyKeOps. Activity: pushed 2026-05-12.
- Verdict: REIMPLEMENT-FROM-PAPER. The license would allow transliteration, but the code is torch-array-language; the algorithm (symmetric Sinkhorn, ε-scaling, multiscale truncation) is the thing to carry over.

### 6. KeOps
- URL: https://github.com/getkeops/keops ; license `licence.txt` = MIT. C++/CUDA code generation for kernel reductions; pushed 2026-07-17. Verdict: REFERENCE-ONLY (its "online" log-sum-exp reduction pattern is what you'd write in WGSL).

### 7. OTT-JAX
- URL: https://github.com/ott-jax/ott ; LICENSE = Apache-2.0. Sinkhorn (momentum, Anderson acceleration, ε-scheduling, initializers), low-rank Sinkhorn, Gromov-Wasserstein and fused GW, low-rank GW, Wasserstein barycenters, neural OT (ICNN, Monge gap), quadratic/linear problem abstractions. Paper: Cuturi et al., arXiv:2201.12324. 215 MB repo, JAX-only. Pushed 2026-09-03. Verdict: REFERENCE-ONLY (Apache-2.0 would permit porting, but nothing compiles; use its tests as oracles).

### 8. Geogram / exploragram semi-discrete OT
- Important location note: the OT code is not in BrunoLevy/geogram `src/lib` anymore (only geogram, geogram_gfx, third_party). It lives in https://github.com/BrunoLevy/exploragram (`optimal_transport/`: optimal_transport{,_2d,_3d,_on_surface}.{h,cpp}, VSDM, linear_least_squares, sampling). The alicevision/geogram mirror still carries old GPL-2 "OGF/Graphite" headers on these files; do not source from that mirror.
- License: geogram LICENSE = BSD-3-Clause; exploragram LICENSE = BSD-3-Clause (Bruno Levy 2023); `optimal_transport.h` header = "Copyright (c) 2000-2022 Inria ... Redistribution and use ... permitted" (BSD-3). GitHub's API says NOASSERTION for geogram only because of bundled third-party files. Commercial: yes.
- Algorithms: semi-discrete W2 between a simplicial mesh density and Diracs via Laguerre/power diagrams; Newton (Kitagawa, Mérigot, Thibert) and BFGS (HLBFGS); multilevel; 2D, 3D, surface variants; VSDM.
- Papers: Aurenhammer, Hoffmann, Aronov 1998; Mérigot SGP 2011; Lévy, "A numerical algorithm for L2 semi-discrete OT in 3D", M2AN 2015 (arXiv:1409.1279); Kitagawa, Mérigot, Thibert (arXiv:1603.05579); Lévy, Ray, Mérigot, Leclerc JCP 2025 (distributed Voronoi).
- Deps: geogram Delaunay, RVD, OpenNL, HLBFGS; includes `geogram/NL/nl.h`. Geogram itself has Emscripten in-browser demos, so a wasm build is feasible but multi-MB.
- Activity: exploragram pushed 2026-04-21 (13 commits, 523 KB); geogram 2026-09-13.
- Verdict: PORT if you need semi-discrete OT in 3D; for 2D consider REIMPLEMENT (power diagram + Newton is a few hundred lines on top of any Delaunay).

### 9. Hera
- URL: https://github.com/anigmetov/hera
- License: `license.txt` = GPL-3 for the whole, with an explicit carve-out: "The following components are additionally licensed under BSD 3-Clause License: common, bottleneck, Wasserstein", and a note that PHAT (GPL) is only used for the matching distance. Commercial: yes for bottleneck + Wasserstein on persistence diagrams; no for matching distance.
- Algorithms: bottleneck via geometric Hopcroft-Karp with kd-tree neighbor search; q-Wasserstein via auction algorithm (Bertsekas) with ε-scaling and relative-error termination; matching distance for 2-parameter persistence (GPL part).
- Papers: Kerber, Morozov, Nigmetov, "Geometry Helps to Compare Persistence Diagrams", JEA 2017; Kerber & Nigmetov SoCG 2020 (matching distance).
- Deps: C++14, Boost (headers), TBB listed as required in README; verify it's optional for the two BSD dirs before porting; pybind11 bundled. 4.1 MB repo. Pushed 2026-04-17.
- Verdict: PORT (BSD-3 dirs). Directly relevant to the TDA stack; note GUDHI's Python `wasserstein` uses POT/hera anyway.

### 10. Rust crates
- kachark/rust-optimal-transport (https://github.com/kachark/rust-optimal-transport): MIT; EMD = Bonneel C++ via `cxx`; Sinkhorn-Knopp, Greedy Sinkhorn, unbalanced Sinkhorn in ndarray; pushed 2024-03-31, v0.2.0, 13 stars. Not pure Rust; REFERENCE-ONLY.
- lattice-transport (https://crates.io/crates/lattice-transport, repo https://github.com/ohdearquant/lattice, repo license Apache-2.0, crate MIT OR Apache-2.0): pure Rust, "no BLAS/LAPACK", log-domain Sinkhorn with ε-scaling, debiased Sinkhorn divergence, sparse plan extraction, fixed/free-support barycenters, unbalanced KL, preallocated `SinkhornWorkspace`; ~4.2k LOC, v0.9.0 2026-08-10, marked unstable, 22 releases since May 2026; rayon + serde deps. PORT (best pure-Rust Sinkhorn found).
- ruvector-math / ruvector-math-wasm (https://github.com/ruvnet/ruvector, MIT): log-stabilized Sinkhorn, sliced Wasserstein, Gromov-Wasserstein, wasm-bindgen exports `WasmSinkhorn`, `WasmSlicedWasserstein`, `WasmGromovWasserstein`; nalgebra 0.33 + rand; crate 0.1.31 (Jan/Sep 2026), 23 downloads. Only existing OT-in-wasm artifact found. PORT the crate out of the monorepo or REFERENCE.
- rbp-transport (https://crates.io/crates/rbp-transport, MIT, from robopoker): Sinkhorn + Greenkhorn; 1.0.0 2026-02-12. REFERENCE-ONLY.
- optimal-transport (wplohrmann): 138 LOC, 2020, MIT in repo, "non-standard" in crate metadata. Ignore.

### 11. C++ / R
- transport (R): https://cran.r-project.org/web/packages/transport/index.html, GPL (>=2), 0.15-4 (2024-09-16). Contains networkflow (Bonneel), shortlist and revsimplex (Gottschlich), aha/power diagrams (Bähre), semidiscrete1 (Hartmann), shielding (Schmitzer). REIMPLEMENT-FROM-PAPER (shortlist: Gottschlich & Schuhmacher 2014; shielding: Schmitzer 2016).
- MultiScaleOT: https://github.com/bernhard-schmitzer/MultiScaleOT ; license page https://bernhard-schmitzer.github.io/MultiScaleOT/build/html/license.html = BSD-3-Clause; older https://github.com/bernhard-schmitzer/optimal-transport/blob/master/v0.2.0/LICENSE = BSD-3. Caveat: no LICENSE file in the current repo root (GitHub API license = null); ask for one to be added before shipping. C++ + pybind11. Algorithms: ShortCut sparse multi-scale LP solver (Schmitzer JMIV 2016; needs an LP backend, CPLEX/LEMON) and SparseSinkhorn stabilized sparse Sinkhorn with kernel truncation (Schmitzer SISC 2019). 13 MB repo, pushed 2025-03-06. PORT (SparseSinkhorn); the ShortCut path could be re-backed by the POT simplex.
- OTGroupGoe/DomainDecomposition: no license; C++; pushed 2024-10-30. REFERENCE-ONLY (paper: Bonafini & Schmitzer, "Domain decomposition for entropy regularized OT"; flow updates arXiv:2405.09400).
- GridOT (Rauch & Zanotti, arXiv:2502.20905): claims open source, 2 to 4x faster than Schmitzer's on DOTmark; repo not located in this survey.
- COOT: https://github.com/ievred/COOT MIT (Python notebooks, 2020); also `ot.coot` in POT. REIMPLEMENT (alternating linear OT solves).
- otmap (https://github.com/ggael/otmap): core GPL-3, utils MPL-2.0. REIMPLEMENT-FROM-PAPER (Nader & Guennebaud, "Instant Transport Maps on 2D Grids", SIGGRAPH Asia 2018).
- thaler-lab/Wasserstein: GPL-3.0-only wrapper around Bonneel/POT simplex. Skip.
- gnardari/wasserstein: MIT single header, matches scipy 1D `wasserstein_distance`. Trivial.
- hdeplaen/sinkhorn (LibTorch), ucascnic/CudaOT: REFERENCE-ONLY.

### 12. OT in WebAssembly / WebGPU / JS
Searches for "optimal transport webassembly", "sinkhorn webgpu", "wasserstein wasm", "sinkhorn.js", npm-scoped and Observable-scoped queries turned up nothing purpose-built other than `ruvector-math-wasm`. No npm package for Sinkhorn/EMD exists; the closest generic thing is `@cedoor/nfa` (TypeScript network-flow algorithms, https://github.com/cedoor/network-flow-algorithms). No WebGPU Sinkhorn project exists. This is greenfield.

### 13. WebGPU building blocks (out of scope but useful)
- webgpu-blas: https://github.com/milhidaka/webgpu-blas MIT, sgemm only, last push 2024-08-29 (stale API era; WGSL may need updating).
- gpu.js: https://github.com/gpujs/gpu.js MIT, active (2026-08-05), WebGPU backend compiling kernels to WGSL; heavier abstraction than we want for a log-sum-exp kernel.
- wgpu-matrix: MIT, 4x4 math only.
- Recommendation: hand-written WGSL for `u ← log a − LSE_j((v_j − C_ij)/ε)` is ~100 lines; no library needed.

### 14. Reference implementations (CUDA/JAX)
OTT-JAX (Apache-2.0); FastSinkhorn (log-domain, warp reductions, arXiv:2605.00837); FlashSinkhorn (IO-aware, arXiv:2602.03067); KeOps online reductions; CudaOT. Use for algorithm structure and as numeric oracles.

## Ranked shortlist: what could be ported directly

1. POT `ot/lp` network simplex (MIT + BSL-1.0): exact EMD/W_p, dense/sparse/lazy-cost variants, std-lib only.
2. Hera `bottleneck` + `wasserstein` dirs (BSD-3): persistence-diagram distances (auction + geometric Hopcroft-Karp); header-only; confirm TBB is optional.
3. lattice-transport (MIT/Apache-2.0): pure-Rust log-domain Sinkhorn, ε-scaling, unbalanced, debiased divergence, barycenters; `wasm32-unknown-unknown` with rayon feature off. API unstable.
4. FastEMD `emd_hat` (BSD-3): thresholded-ground-distance EMD on histograms; header-only; only if that variant is needed.
5. MultiScaleOT SparseSinkhorn (BSD-3 per docs; get a LICENSE file committed): multiscale + kernel truncation. Alternate: exploragram semi-discrete OT (BSD-3) if 3D semi-discrete W2 is on the roadmap and a multi-MB geogram wasm is acceptable.

Decision taken: none of these was ported. See `DECISIONS.md` ADR-003.

## Algorithms to reimplement from papers (no portable permissive code exists)

- Multiscale / ε-scaling Sinkhorn with kernel truncation and debiasing: Feydy et al. AISTATS 2019; Feydy thesis 2020; Schmitzer SISC 2019. (GeomLoss is torch/KeOps.)
- Unbalanced Sinkhorn divergences (KL/TV marginals, "reach"): Chizat, Peyré, Schmitzer, Vialard 2018; Séjourné et al. 2019. (Readable MIT reference: UnbalancedOptimalTransport.jl.)
- Low-rank Sinkhorn: Scetbon, Cuturi, Peyré ICML 2021 (OTT-JAX only).
- Gromov-Wasserstein / fused GW (entropic and conditional-gradient): Peyré, Cuturi, Solomon ICML 2016; Vayer et al. 2019. (POT/OTT Python only; ruvector has a small Rust GW to check against.)
- Wasserstein barycenters, free support: Cuturi & Doucet ICML 2014; Benamou et al. SISC 2015; debiased: Janati et al. 2020.
- Sliced / max-sliced Wasserstein: Rabin et al. 2012, Bonneel et al. 2015, Deshpande et al. 2019 (trivial; ruvector has a Rust version).
- Semi-discrete OT in 2D via power diagrams + damped Newton: Aurenhammer et al. 1998; Mérigot 2011; Kitagawa, Mérigot, Thibert 2019 (if we don't want to ship geogram).
- Shortlist / shielding-neighborhood simplex (transport R is GPL): Gottschlich & Schuhmacher 2014; Schmitzer JMIV 2016.
- Instant transport maps on 2D grids (otmap is GPL): Nader & Guennebaud 2018.
- WebGPU Sinkhorn kernels: no prior art; write WGSL log-sum-exp reductions following Cuturi 2013 + Schmitzer 2019, using FastSinkhorn/FlashSinkhorn for tiling structure.

## License compliance notes for the wasm bundle
- BSL-1.0 (LEMON-derived simplex): keep the header notice in source; nothing required in the shipped `.wasm`.
- MIT / BSD-3: ship copyright + license text in an about/third-party-notices page (BSD-3 binary clause requires it "in the documentation and/or other materials").
- Apache-2.0 (if you transliterate from OTT): carry NOTICE and mark modified files.
- Avoid: transport (R), otmap core, Komiske Wasserstein, Hera's matching-distance/PHAT (all GPL); SemiDiscreteOT (LGPL-3, relinking clause is awkward for a single wasm blob); DomainDecomposition, SinkhornAutoDiff, pysdot (no verified license).
- Current state of this repo: no third-party code in the wasm; `ot-core` has zero runtime dependencies. POT is a dev-time oracle only (Python, never linked or shipped).

## Sources
- POT: https://github.com/PythonOT/POT, https://raw.githubusercontent.com/PythonOT/POT/master/ot/lp/network_simplex_simple.h, https://raw.githubusercontent.com/PythonOT/POT/master/ot/lp/EMD.h
- Bonneel: https://github.com/nbonneel/network_simplex, https://raw.githubusercontent.com/nbonneel/network_simplex/master/network_simplex_simple.h
- LEMON license mirror: https://raw.githubusercontent.com/bekaus/lemon-1.2.1/master/LICENSE ; https://en.wikipedia.org/wiki/LEMON_(C%2B%2B_library)
- FastEMD: https://github.com/ofirpele/FastEMD, https://raw.githubusercontent.com/ofirpele/FastEMD/master/src/LICENSE.txt, https://raw.githubusercontent.com/ofirpele/FastEMD/master/src/emd_hat.hpp ; fork https://github.com/tillhainbach/FastEMD ; https://github.com/wmayner/pyemd
- GeomLoss: https://github.com/jeanfeydy/geomloss, https://www.kernel-operations.io/geomloss/
- KeOps: https://raw.githubusercontent.com/getkeops/keops/main/licence.txt
- OTT-JAX: https://github.com/ott-jax/ott, https://raw.githubusercontent.com/ott-jax/ott/main/LICENSE
- Geogram / exploragram: https://raw.githubusercontent.com/BrunoLevy/geogram/main/LICENSE, https://github.com/BrunoLevy/exploragram, https://raw.githubusercontent.com/BrunoLevy/exploragram/main/LICENSE, https://raw.githubusercontent.com/BrunoLevy/exploragram/main/optimal_transport/optimal_transport.h, https://github.com/BrunoLevy/geogram/wiki/Publications ; stale GPL mirror: https://github.com/alicevision/geogram
- Hera: https://github.com/anigmetov/hera, https://api.github.com/repos/anigmetov/hera/license
- Rust: https://github.com/kachark/rust-optimal-transport, https://crates.io/crates/lattice-transport, https://docs.rs/lattice-transport, https://crates.io/crates/ruvector-math-wasm, https://docs.rs/ruvector-math-wasm, https://github.com/ruvnet/ruvector, https://crates.io/crates/rbp-transport, https://github.com/wplohrmann/optimal-transport-rs
- transport R: https://cran.r-project.org/web/packages/transport/index.html
- MultiScaleOT: https://github.com/bernhard-schmitzer/MultiScaleOT, https://bernhard-schmitzer.github.io/MultiScaleOT/build/html/license.html, https://bernhard-schmitzer.github.io/MultiScaleOT/build/html/overview.html, https://github.com/bernhard-schmitzer/optimal-transport/blob/master/v0.2.0/LICENSE, https://github.com/OTGroupGoe/DomainDecomposition
- Others: https://github.com/ievred/COOT, https://github.com/ggael/otmap, https://github.com/thaler-lab/Wasserstein, https://github.com/gpeyre/SinkhornAutoDiff, https://github.com/gnardari/wasserstein, https://github.com/JuliaOptimalTransport/OptimalTransport.jl, https://github.com/ericphanson/UnbalancedOptimalTransport.jl, https://github.com/SemiDiscreteOT/SemiDiscreteOT, https://github.com/sd-ot/pysdot, https://github.com/s-u/emdist, https://ai.stanford.edu/~rubner/emd/emd.c
- WebGPU: https://github.com/milhidaka/webgpu-blas, https://github.com/gpujs/gpu.js, https://github.com/greggman/wgpu-matrix
- GPU refs: https://arxiv.org/abs/2605.00837, https://arxiv.org/pdf/2602.03067, https://github.com/ucascnic/CudaOT, https://arxiv.org/abs/2502.20905
