# Related software

Optimal-transport and related libraries, and what each one is to topolab OT: the
source of code that topolab OT contains, a test oracle, a design reference (a
convention, formulation or pattern followed without its code), or none of
these. Licences are as recorded from each project's LICENSE file or source
headers in a survey on 2026-09-14 (LEMON's and POT's checked again on
2026-10-10); they are a reading, not legal advice. The notices that topolab OT
must carry are in `THIRD_PARTY_LICENSES.md`.

## Used by topolab OT

| Software | Licence | Relation |
|---|---|---|
| [LEMON](https://lemon.cs.elte.hu/) 1.3.1, `lemon/network_simplex.h` | BSL-1.0 | **Code.** The network simplex pivot in `crates/ot-core/src/emd.rs` (block search, leaving arc, flow change, tree and potential updates) is derived from `NetworkSimplex`; the functions and the notice are in `THIRD_PARTY_LICENSES.md`. |
| [POT](https://github.com/PythonOT/POT) 0.9.6 | MIT | **Oracle** for most fixtures (`scripts/gen_fixtures.py`, `scripts/generate_experimental_oracles.py`) and a counterpart in `benchmarks/python_comparison/`. **Design reference** for the barycenter conventions (`barycenter.rs`) and the names and defaults of the Gromov–Wasserstein gradient (`gromov.rs`). No POT code is used. |
| N. Bonneel's `network_simplex_simple.h` (in POT; adapted from an earlier LEMON) | LEMON's notice (BSL-1.0), distributed in POT | Compared with `emd.rs`; not its source: `emd.rs` follows LEMON 1.3.1, which has parts of `updateTreeStructure` this file does not. |
| [SciPy](https://scipy.org/) | BSD-3-Clause | **Oracle:** `linear_sum_assignment`, HiGHS through `linprog`, `cdist`; a benchmark counterpart. `emd/assignment.rs` was compared with `rectangular_lsap.cpp` and shares no code with it. |
| [GUDHI](https://gudhi.inria.fr/) 3.12 | MIT | **Oracle** for the persistence-diagram distances. **Design reference:** `persistence.rs` uses the same transport formulation (one diagonal node per side) and option names (`order`, `internal_p`). |
| [Hera](https://github.com/anigmetov/hera) (through GUDHI) | BSD-3-Clause for `bottleneck/` and `wasserstein/`, GPL-3.0 for the rest | **Oracle** for the bottleneck distance. Compared with `persistence.rs`; no shared code. |
| [networkx](https://networkx.org/) | BSD-3-Clause | **Oracle:** exact integer min-cost-flow optima (`scripts/gen_exact_fixtures.py`). |
| [KeOps](https://www.kernel-operations.io/) and FlashSinkhorn (arXiv:2602.03067) | MIT / paper | **Design reference:** the online log-sum-exp reduction with the cost computed on the fly, used by `gpu/sinkhorn.wgsl`. Their code was not compared. |
| fdlibm, musl, Cephes, SLEEF (`exp`) | various | Compared with `fastmath.rs`: only the split of ln 2 into `LN2_HI` and `LN2_LO` has the same bits as fdlibm's, which the split rule determines. |
| [gatagat/lap](https://github.com/gatagat/lap) (LAPJV) | BSD-2-Clause | Compared with `emd/assignment.rs`: the shared names (`x`, `y`, `v`, `d`, `pred`, `free`) are those of the Jonker–Volgenant paper; no shared code. |

## Surveyed, not used

| Software | Licence | Language | Notes |
|---|---|---|---|
| [GeomLoss](https://github.com/jeanfeydy/geomloss) | MIT | Python (PyTorch, KeOps) | Sinkhorn divergences, ε-scaling, multiscale; topolab OT implements the papers (Feydy et al. 2019; Schmitzer 2019). |
| [OTT-JAX](https://github.com/ott-jax/ott) | Apache-2.0 | Python (JAX) | Sinkhorn variants, low-rank OT, Gromov–Wasserstein, barycenters, neural OT. |
| [FastEMD](https://github.com/ofirpele/FastEMD) | BSD-3-Clause | C++ | EMD with thresholded ground distances (Pele & Werman 2009). |
| [exploragram](https://github.com/BrunoLevy/exploragram) (with geogram) | BSD-3-Clause | C++ | Semi-discrete OT on meshes (Lévy 2015); a reference for the semi-discrete roadmap item. |
| [MultiScaleOT](https://github.com/bernhard-schmitzer/MultiScaleOT) | BSD-3-Clause (per its documentation) | C++ | Sparse multiscale Sinkhorn and the ShortCut LP solver (Schmitzer 2016, 2019). |
| [rust-optimal-transport](https://github.com/kachark/rust-optimal-transport) | MIT | Rust, C++ | EMD through Bonneel's C++ code; Sinkhorn variants. |
| [lattice-transport](https://crates.io/crates/lattice-transport) | MIT OR Apache-2.0 | Rust | Log-domain Sinkhorn, unbalanced, barycenters. |
| [ruvector-math-wasm](https://crates.io/crates/ruvector-math-wasm) | MIT | Rust (wasm-bindgen) | Sinkhorn, sliced and Gromov–Wasserstein exported to WebAssembly. |
| [OptimalTransport.jl](https://github.com/JuliaOptimalTransport/OptimalTransport.jl), [UnbalancedOptimalTransport.jl](https://github.com/ericphanson/UnbalancedOptimalTransport.jl) | MIT | Julia | Readable references for (unbalanced) Sinkhorn divergences. |
| [transport](https://cran.r-project.org/package=transport) (R), [otmap](https://github.com/ggael/otmap), [thaler-lab/Wasserstein](https://github.com/thaler-lab/Wasserstein) | GPL | R, C++ | Excluded as sources of code by licence. |
| [SemiDiscreteOT](https://github.com/SemiDiscreteOT/SemiDiscreteOT) | LGPL-3.0 | C++ (deal.II) | Excluded as a source of code by licence. |
| [pysdot](https://github.com/sd-ot/pysdot), [DomainDecomposition](https://github.com/OTGroupGoe/DomainDecomposition), [SinkhornAutoDiff](https://github.com/gpeyre/SinkhornAutoDiff) | no licence file found | C++, Python | Excluded as sources of code. |

The algorithms behind all of these are cited in `docs/REFERENCES.md` and
discussed in `docs/RESEARCH_ALGORITHMS.md`.
