# topolab-ot

Discrete optimal transport for Python: exact transport by network simplex,
Sinkhorn and half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018), unbalanced transport, fixed-support barycenters,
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
print(soft.converged, f"{soft.transport_cost:.4f}")            # True 1.3334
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
| `sinkhorn`, `sinkhorn_plan`, `sinkhorn_divergence` | entropic transport, its plan from the potentials, half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018) |
| `sinkhorn_unbalanced` | entropic transport with KL-penalised marginals |
| `barycenter` | fixed-support entropic barycenter, plain or debiased (experimental) |
| `entropic_gromov_wasserstein` | entropic Gromov–Wasserstein (experimental) |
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
the npm package's message, and the exact solver's pivot limit `RuntimeError`.
Every function releases the GIL while the engine runs, so threads can solve
problems in parallel.

Memory, in three cases:

- A buffer that cannot be held raises `MemoryError`: the float64 copy of an
  input, the engine's copy of it, an output buffer, or a size that has no
  memory layout (a capacity overflow).
- Input beyond a fixed limit raises `ValueError`, as any other invalid input
  does: `diagram_wasserstein` refuses more than 16,777,216 dense cost entries
  before allocating them.
- Only an allocation that fails in the middle of a computation, when the system
  cannot provide memory the engine asks for, ends the Python process.

`random_directions`, `diagram_wasserstein` and `diagram_bottleneck` call no
host math library, so they give the same bits as the npm package on every
host. The other solvers call the platform's `exp`, `log` and `pow`, whose last
bits can differ from the ones the WebAssembly build links; the package's tests
compare their results with the npm package's within the tolerances of the npm
package's own tests.

The WebGPU solvers of the npm package (`GpuSinkhorn`, `GpuMatmul`) have no
counterpart here.

## Documentation

- Getting started in Python (install, arrays, results, errors, threads,
  memory): <https://topolab.ai/ot/docs/getting-started/?lang=python>
- API reference, in Python, from these docstrings:
  <https://topolab.ai/ot/docs/api/?lang=python>
- The guides, with their examples in Python:
  <https://topolab.ai/ot/docs/?lang=python>

The docstrings cite their sources as [n], listed at
<https://topolab.ai/ot/docs/references/>.

## Licence

`MIT AND BSL-1.0 AND SunPro` (SPDX). `LICENSE` holds the MIT terms of
topolab's code. `THIRD_PARTY_LICENSES.md`, in the wheel and the sdist, holds
the Boost Software License 1.0 of the code derived from LEMON, the Sun
Microsystems notice of the code derived from fdlibm, the musl notice, and the
notices of the Rust crates compiled into the extension.
