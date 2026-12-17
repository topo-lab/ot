# topolab OT

[![npm](https://img.shields.io/npm/v/%40topolab%2Fot?label=npm)](https://www.npmjs.com/package/@topolab/ot)
[![PyPI](https://img.shields.io/pypi/v/topolab-ot?label=PyPI)](https://pypi.org/project/topolab-ot/)
[![crates.io](https://img.shields.io/crates/v/topolab-ot?label=crates.io)](https://crates.io/crates/topolab-ot)
[![docs.rs](https://img.shields.io/docsrs/topolab-ot?label=docs.rs)](https://docs.rs/topolab-ot)
[![licence](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

Discrete optimal transport in Rust, with packages for TypeScript, Python and Rust: exact transport with an optimality certificate, entropic transport by Sinkhorn, unbalanced, sliced and one-dimensional transport, barycenters, Gromov–Wasserstein, and exact distances between persistence diagrams.

The three packages call one Rust engine. In a browser and in Node.js it runs as WebAssembly, and the npm package adds a WebGPU Sinkhorn kernel; in Python and in Rust it runs natively.

- [Documentation](https://topolab.ai/ot/docs/): getting started, guides and concepts in TypeScript, Python and Rust
- [API reference](https://topolab.ai/ot/docs/api/): every function and option in the three languages
- [Playground](https://topolab.ai/ot/playground): the library running in the browser

## Install

| Language | Package | Install | Needs |
|---|---|---|---|
| TypeScript, JavaScript | [`@topolab/ot`](https://www.npmjs.com/package/@topolab/ot) on npm | `npm install @topolab/ot` | Node.js 20 or later, or a browser with the WebAssembly features of Chrome 96, Firefox 89 and Safari 16.4; WebGPU for `GpuSinkhorn` only |
| Python | [`topolab-ot`](https://pypi.org/project/topolab-ot/) on PyPI | `pip install topolab-ot` | CPython 3.10 or later, NumPy 1.23 or later |
| Rust | [`topolab-ot`](https://crates.io/crates/topolab-ot) on crates.io | `cargo add topolab-ot` | Rust 1.86 or later |

None of them needs a C or C++ compiler. Each package's README says what it needs and what it was tested on: [npm](packages/ot-wasm/README.npm.md), [Python](python/README.md), [Rust](crates/ot-core/README.md).

## First computation

Exact and entropic transport between two clouds of three points, in each language.

TypeScript:

```js
import * as ot from "@topolab/ot";

await ot.load();

const x = ot.pointCloud([[0, 0], [1, 0], [0, 1]]);   // { coords: Float64Array, d: 2 }
const y = ot.pointCloud([[1, 1], [2, 0], [0, 2]]);
const a = [1 / 3, 1 / 3, 1 / 3];                     // weights of x
const b = [1 / 3, 1 / 3, 1 / 3];                     // weights of y

const M = ot.pairwiseCost(x, y);                     // 3×3 squared Euclidean costs, row-major
const exact = ot.emd(a, b, M);                       // exact optimal transport
console.log(exact.cost.toFixed(6));                  // '1.333333'
// The LP-duality certificate of the exact result holds:
console.log(ot.emdVerify(a, b, M, exact).ok);        // true

const soft = ot.sinkhorn(a, b, M, { reg: 0.1 });     // entropic transport
console.log(soft.converged, soft.transportCost.toFixed(4));   // true, '1.3334'
```

Python:

```python
import numpy as np
import topolab_ot as ot

x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])   # 3 source points
y = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])   # 3 target points
a = np.full(3, 1 / 3)                                # weights of x
b = np.full(3, 1 / 3)                                # weights of y

M = ot.pairwise_cost(x, y)                           # (3, 3) squared Euclidean costs
exact = ot.emd(a, b, M)                              # exact optimal transport
print(f"{exact.cost:.6f}")                           # 1.333333
print(exact.plan.shape)                              # (3, 3)
print(ot.emd_verify(a, b, M, exact).ok)              # True: the LP-duality certificate holds

soft = ot.sinkhorn(a, b, M, reg=0.1)                 # entropic transport
print(soft.converged, f"{soft.transport_cost:.4f}")            # True 1.3334
```

Rust:

```rust
use topolab_ot::certificate::verify;
use topolab_ot::cost::{pairwise, Metric};
use topolab_ot::emd::{emd, EmdOptions};
use topolab_ot::sinkhorn::{sinkhorn, SinkhornOptions};
use topolab_ot::OtError;

fn main() -> Result<(), OtError> {
    // 3 points in the plane, row-major: (0, 0), (1, 0), (0, 1)
    let x = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let y = [1.0, 1.0, 2.0, 0.0, 0.0, 2.0];
    let a = [1.0 / 3.0; 3]; // weights of x
    let b = [1.0 / 3.0; 3]; // weights of y

    let cost = pairwise(&x, &y, 2, Metric::SqEuclidean)?; // 3 × 3, row-major
    let exact = emd(&a, &b, &cost, &EmdOptions::default())?; // exact optimal transport
    println!("{:.6}", exact.cost); // 1.333333
    // The LP-duality certificate holds:
    println!("{}", verify(&a, &b, &cost, &exact, 1e-9).is_ok()); // true

    let opts = SinkhornOptions { reg: 0.1, ..SinkhornOptions::default() };
    let soft = sinkhorn(&a, &b, &cost, &opts)?; // entropic transport
    println!("{} {:.4}", soft.converged, soft.transport_cost); // true 1.3334
    println!("{}", soft.plan(&a, &b, &cost, 0.1)?.len()); // 9
    Ok(())
}
```

## What it computes

- Exact transport (the transportation linear program) by network simplex, with dual potentials and a check of the LP-duality certificate.
- Entropic transport by Sinkhorn, with ε-scaling, its plan, and half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018).
- Unbalanced entropic transport, with a Kullback–Leibler penalty on the marginals.
- One-dimensional and sliced Wasserstein distances.
- Fixed-support entropic barycenters, plain or debiased (debiased: experimental).
- Entropic Gromov–Wasserstein (experimental).
- The exact Wasserstein and bottleneck distances between persistence diagrams, with the matching.
- In the npm package, Sinkhorn between point clouds on WebGPU, in f32, without the cost matrix in memory.

[docs/NUMERICAL_CONTRACTS.md](docs/NUMERICAL_CONTRACTS.md) says which independent reference each solver is tested against, and how far. The persistence-diagram distances give the same bits on every target; the other solvers call the platform's `exp`, `ln` and `powf`, so their last bits can differ between targets.

## The repository

| Path | Contents | Published as |
|---|---|---|
| [`crates/ot-core`](crates/ot-core) | The solvers, in pure Rust | `topolab-ot` on crates.io |
| [`crates/ot-wasm`](crates/ot-wasm) | The WebAssembly bindings of the solvers (wasm-bindgen) | Part of `@topolab/ot` |
| [`packages/ot-wasm`](packages/ot-wasm) | The TypeScript API over the WebAssembly module, the WebGPU kernels and the package's tests | `@topolab/ot` on npm |
| [`python`](python) | The Python package: the same solvers, compiled into the wheel | `topolab-ot` on PyPI |
| [`crates/memory-phase`](crates/memory-phase) | Support crate: allocation sizes that cannot overflow on 32-bit WebAssembly | `topolab-memory-phase` on crates.io |
| [`crates/musl-math`](crates/musl-math) | Support crate: musl's `exp`, `log`, `pow` and `hypot`, with the same bits on every target | `topolab-musl-math` on crates.io |
| [`docs`](docs) | The architecture, numerical contracts and the list of references | |
| [`benchmarks`](benchmarks) | Timings and comparisons with other libraries | |

`cargo add topolab-ot` brings in the two support crates by itself; the Python wheel and the npm package have them compiled in. The two support crates are copies of [topolab TDA](https://github.com/topo-lab/tda)'s, which uses them too.

The documentation, [topolab.ai/ot/docs](https://topolab.ai/ot/docs/), is built from a separate repository; this one holds the library. [packages/ot-wasm/README.md](packages/ot-wasm/README.md) is the full manual of the TypeScript package. The tests run every example in it as written.

## Build from source

The Rust version is pinned in `rust-toolchain.toml`. The WebAssembly build also needs `wasm-bindgen-cli`, in the version of `wasm-bindgen` in `Cargo.lock`, and binaryen (`wasm-opt`, `wasm-dis`); the npm package needs Node.js 20 or later.

```bash
git clone https://github.com/topo-lab/ot.git
cd ot
cargo test --workspace --release                              # the crates
scripts/build_wasm.sh                                         # the WebAssembly module, into packages/ot-wasm/pkg/
cd packages/ot-wasm && npm ci && npm run build:ts && npm test # the npm package
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the other checks and what each test suite compares against.

## Citing

To cite the software, use [CITATION.cff](CITATION.cff), which GitHub shows under "Cite this repository". The papers each method follows are listed in [docs/REFERENCES.md](docs/REFERENCES.md) and on the documentation's [References](https://topolab.ai/ot/docs/references/) page; cite them for the research the library implements.

## Security

Report vulnerabilities privately, as [SECURITY.md](SECURITY.md) describes, not in a public issue.

## Licence

topolab's code is MIT ([LICENSE](LICENSE)). The network simplex pivot is derived from LEMON (Boost Software License 1.0), and the logarithm used for random directions is derived from fdlibm; [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) has the notices.
