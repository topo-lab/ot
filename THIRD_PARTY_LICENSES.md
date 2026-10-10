# Third-Party Licenses

The compiled WebAssembly (`packages/ot-wasm/pkg/ot_wasm_bg.wasm`) is built from
`crates/ot-core` and `crates/ot-wasm` only. `ot-core` has **no dependencies**.
Every solver is original Rust written from the primary papers listed in
`docs/RESEARCH_ALGORITHMS.md`; no third-party optimal-transport code is
ported, transcribed or linked. This package is licensed MIT (see LICENSE).

## Build-time and binding dependencies (compiled into the .wasm / .js glue)

| Component | License | Use |
|---|---|---|
| wasm-bindgen, js-sys | MIT OR Apache-2.0 | JS/wasm bindings and generated glue |
| Rust standard library (`core`, `alloc`, `std` for wasm32) | MIT OR Apache-2.0 | runtime |
| binaryen `wasm-opt` | Apache-2.0 | post-link optimisation (tool only, nothing linked) |

## Test-time only (never shipped)

| Component | License | Use |
|---|---|---|
| POT (Python Optimal Transport) 0.9.6 | MIT | oracle for `test/fixtures/*.json` via `scripts/gen_fixtures.py` and `scripts/generate_experimental_oracles.py` |
| GUDHI 3.12 (`gudhi.wasserstein`, `gudhi.bottleneck_distance`) | MIT | oracle for `test/fixtures/persistence.json` (black box) |
| Hera (through GUDHI, `gudhi.hera`) | BSD-3-Clause | second bottleneck oracle (black box) |
| SciPy | BSD-3-Clause | second oracle: `linear_sum_assignment`, HiGHS `linprog`, `cdist` |
| networkx | BSD-3-Clause | exact min-cost-flow optima for `test/fixtures/emd_exact.json` |
| NumPy | BSD-3-Clause | fixture generation |
| serde, serde_json | MIT OR Apache-2.0 | reading fixtures in `cargo test` |
| criterion | MIT OR Apache-2.0 | benchmarks |
| TypeScript, @webgpu/types | Apache-2.0 / BSD-3-Clause | type checking |

## Algorithmic provenance (papers, not code)

The network simplex follows the textbook spanning-tree index scheme (Kennington
& Helgason 1980; Orlin 1997) with block-search pivoting (Grigoriadis 1986), the
same design the LEMON library (Boost Software License 1.0) and N. Bonneel's
OT-specialised variant use. Our implementation is written from that design, not
from their source. The assignment path of `emd` (`emd/assignment.rs`) follows
the shortest-augmenting-path method of Jonker & Volgenant (1987) and sums its
exact signs with Shewchuk's expansion arithmetic (1997), both written from the
papers; no assignment solver's code (SciPy's, LAPJV implementations) was read
or ported. All other algorithms cite their papers in the module docs.
