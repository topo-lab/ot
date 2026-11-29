# topolab-ot

Discrete optimal transport for Python: exact transport by network simplex,
Sinkhorn and its divergence, unbalanced transport, fixed-support barycenters,
entropic Gromov–Wasserstein, 1-D and sliced Wasserstein, and the Wasserstein
and bottleneck distances between persistence diagrams.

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
print(soft.converged, f"{soft.cost:.4f}")            # True 1.3334
```

## Install

```
pip install topolab-ot
```

One wheel per platform serves CPython 3.10 and later. The only runtime
dependency is NumPy (1.23 or later).

## The package

The functions are those of the npm package
[`@topolab/ot`](https://topolab.ai/ot/docs/) on the CPU, with the same
options and defaults, computed by the same Rust engine
([`topolab-ot`](https://crates.io/crates/topolab-ot) on crates.io) in float64,
called natively. Names are in snake_case (`pairwiseCost` is `pairwise_cost`,
`maxIter` is `max_iter`), and options are keyword-only arguments.

| Function | Computes |
|---|---|
| `emd`, `emd_verify` | exact transport (the transportation LP) and a check of its LP-duality certificate |
| `sinkhorn`, `sinkhorn_plan`, `sinkhorn_divergence` | entropic transport, its plan from the potentials, the Sinkhorn divergence |
| `sinkhorn_unbalanced` | entropic transport with KL-penalised marginals |
| `barycenter` | fixed-support entropic barycenter, plain or debiased (experimental) |
| `gromov_wasserstein` | entropic Gromov–Wasserstein (experimental) |
| `wasserstein_1d`, `sliced_wasserstein`, `random_directions` | transport on the line, its average over directions, seeded unit directions |
| `diagram_wasserstein`, `diagram_bottleneck` | exact distances between persistence diagrams, with a matching |
| `pairwise_cost` | squared Euclidean, Euclidean and Minkowski cost matrices |

Inputs are NumPy arrays or anything `numpy.asarray` accepts, converted to
float64 once. Weights are 1-D arrays, a cost matrix between `n` sources and
`m` targets is an `(n, m)` array, a point cloud an `(n, d)` array, and a
persistence diagram a `(k, 2)` array of `(birth, death)` points, with
`death = inf` for a class that persists. Results are NumPy arrays and frozen
dataclasses with the fields of the npm results in snake_case.

A wrong type raises `TypeError`, an argument out of range `ValueError` with
the npm package's message, the exact solver's pivot limit `RuntimeError`, and
a buffer that cannot be held `MemoryError`. If memory runs out
while the engine is computing, the Python process ends: native Rust code
cannot turn that into a `MemoryError`. Every function releases the GIL
while the engine runs, so threads can solve problems in parallel.

`random_directions` and `diagram_wasserstein` call no host math library, so
they give the same bits as the npm package on every host. The other solvers
call the platform's `exp`, `log` and `pow`, whose last bits can differ from
the ones the WebAssembly build links; the package's tests compare their
results with the npm package's within the tolerances of the npm package's own
tests.

The WebGPU solvers of the npm package (`GpuSinkhorn`, `GpuMatmul`) have no
counterpart here.

## Documentation

The guides, the numerical contracts and the references of the npm package
apply: <https://topolab.ai/ot/docs/>. The docstrings cite their sources as [n],
listed at <https://topolab.ai/ot/docs/references/>.

## Licence

MIT, with the notices of the code derived from LEMON (Boost Software License
1.0), fdlibm (Sun Microsystems) and musl, and of the Rust crates compiled
into the extension, in `THIRD_PARTY_LICENSES.md`.
