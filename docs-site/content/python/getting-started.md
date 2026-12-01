---
title: Getting started (Python)
description: Install topolab-ot from PyPI, run a first exact and entropic solve, and the conventions of the Python package (names, arrays, results, errors, threads, memory).
---

The Python package `topolab-ot` calls the Rust engine of `@topolab/ot` natively, in float64. It has the CPU functions of the npm package, with the same options and defaults; the WebGPU solvers are in the npm package only.

## Install

```sh
pip install topolab-ot
```

It needs CPython 3.10 or later and NumPy 1.23 or later, its only runtime dependency. One wheel per platform serves every CPython from 3.10 on:

- macOS, arm64 and x86_64;
- Linux (manylinux_2_28, glibc 2.28 or later), x86_64 and aarch64;
- Windows, x86_64.

On another platform pip builds the source distribution, which needs a Rust toolchain, version 1.86 or later.

## First computation

The first computation of [Getting started](/getting-started/#first-computation) in Python: three points against three points in the plane, with uniform weights. `emd` gives the exact optimum and `emd_verify` checks its LP-duality certificate; `sinkhorn` gives the entropic solution at ε = 0.1.

```python
import numpy as np
import topolab_ot as ot

x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # 3 points in the plane
y = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
a = np.full(3, 1 / 3)  # weights of x
b = np.full(3, 1 / 3)  # weights of y

M = ot.pairwise_cost(x, y)  # (3, 3) squared Euclidean costs
exact = ot.emd(a, b, M)  # exact optimal transport
print(f"{exact.cost:.6f}")  # 1.333333
# The LP-duality certificate holds:
print(ot.emd_verify(a, b, M, exact).ok)  # True

soft = ot.sinkhorn(a, b, M, reg=0.1)  # entropic transport
print(soft.converged, f"{soft.cost:.4f}")  # True 1.3334
# converged means marginal_error <= tol (default 1e-9):
print(soft.marginal_error <= 1e-9)  # True
print(ot.sinkhorn_plan(a, b, M, soft.f, soft.g, 0.1).shape)  # (3, 3)
```

Each comment after a `print` is what the line prints. Every guide shows its example in Python after the JavaScript one.

## Names and options

Functions, options and result fields are the npm package's in snake_case: `pairwiseCost` is `pairwise_cost`, `maxIter` is `max_iter`, `regM` is `reg_m`, `marginalError` is `marginal_error`, `costXY` is `cost_xy`. The arrays a function computes on are positional arguments; every option is a keyword-only argument with the npm default. Options that npm requires (`reg`, `reg_m`, `order`, `projections`) are keyword-only arguments without a default.

Three signatures differ from npm because NumPy arrays carry their shape:

- a point cloud is an `(n, d)` array, so there is no `pointCloud`;
- `barycenter(hists, M, weights, ...)` takes the histograms as a `(k, n)` array, without npm's `n` argument;
- `wasserstein_1d` and `sliced_wasserstein` take the weights `a` and `b` as keyword arguments.

[API reference (Python)](/api/python/) lists every function with its signature.

## Arrays

Inputs are NumPy arrays or anything `numpy.asarray` accepts (lists, tuples), with integer or floating-point entries; each is converted to a C-contiguous float64 array once. Booleans, complex numbers, strings and objects are refused with a `TypeError`.

| Input                         | Shape                                                                   |
| ----------------------------- | ----------------------------------------------------------------------- |
| Weights, potentials, 1-D data | `(n,)`                                                                  |
| Cost matrix                   | `(n, m)`, or its `n * m` entries row-major, as npm takes it             |
| Point cloud                   | `(n, d)`, with `n` and `d` at least 1                                   |
| Histograms of `barycenter`    | `(k, n)`; a 1-D array is one histogram                                  |
| Persistence diagram           | `(k, 2)` of `(birth, death)` points, or its `2 k` entries; `death = inf` for a class that persists |

The outputs are NumPy arrays:

| Output                                                                    | dtype   | Shape                                                    |
| ------------------------------------------------------------------------- | ------- | -------------------------------------------------------- |
| `pairwise_cost`, `sinkhorn_plan`, the `plan` of `emd` and `gromov_wasserstein` | float64 | `(n, m)`                                          |
| `random_directions`                                                       | float64 | `(count, d)`                                             |
| Potentials `f`, `g`, `u`, `v`; `barycenter`; `mass` of `emd`              | float64 | `(n,)` or `(m,)`                                         |
| `support` of `emd`                                                        | uint32  | flat indices `i * m + j` of the plan's non-zero entries |
| `matching` of the diagram distances                                       | int32   | `(k, 2)` pairs of point indices, `-1` for the diagonal  |

Costs, distances and other scalars are Python `float`, `int` and `bool`.

## Result classes

Each solver returns a frozen dataclass whose fields are the npm result's, in snake_case:

| Function                                      | Result                     |
| --------------------------------------------- | -------------------------- |
| `sinkhorn`                                    | `SinkhornResult`           |
| `sinkhorn_divergence`                         | `SinkhornDivergenceResult` |
| `sinkhorn_unbalanced`                         | `UnbalancedResult`         |
| `emd`                                         | `EmdResult`                |
| `emd_verify`                                  | `EmdVerification`          |
| `barycenter`                                  | `BarycenterResult`         |
| `gromov_wasserstein`                          | `GromovResult`             |
| `diagram_wasserstein`, `diagram_bottleneck`   | `DiagramMatching`          |

`pairwise_cost`, `sinkhorn_plan` and `random_directions` return an array, and `wasserstein_1d` and `sliced_wasserstein` a `float`.

## Errors

| Exception      | When                                                                                         | npm      |
| -------------- | -------------------------------------------------------------------------------------------- | -------- |
| `TypeError`    | A value of the wrong type, or an unknown keyword argument                                    | `TypeError` |
| `ValueError`   | A value out of range: lengths and shapes, weights, unequal masses, an option out of its range | `RangeError` |
| `RuntimeError` | The exact solver's pivot limit (`max_pivots`)                                                | `Error`  |
| `MemoryError`  | A buffer that cannot be held (see [Memory](#memory))                                          | `RangeError` with `code: "TOO_LARGE"` |

The message of a `ValueError` is the npm package's message with this package's names. Test the exception class, not the message.

```python
import topolab_ot as ot

try:
    ot.sinkhorn([1.0], [1.0], [[0.0]], reg=-1)
except ValueError as error:
    print(error)  # reg must be positive and finite, got -1
```

## Threads

Every function releases the GIL while the engine runs, so threads can solve problems in parallel:

```python
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import topolab_ot as ot

rng = np.random.default_rng(0)
clouds = [(rng.random((200, 2)), rng.random((200, 2))) for _ in range(4)]
w = np.full(200, 1 / 200)


def exact_cost(pair):
    x, y = pair
    return ot.emd(w, w, ot.pairwise_cost(x, y)).cost


with ThreadPoolExecutor(max_workers=4) as pool:
    costs = list(pool.map(exact_cost, clouds))
print(len(costs))  # 4
```

## Memory

- A buffer that cannot be held raises `MemoryError`: the float64 copy of an input, the engine's copy of it, an output buffer, or a size that has no memory layout (a capacity overflow).
- Input beyond a fixed limit raises `ValueError`, as any other invalid input does: `diagram_wasserstein` refuses more than 16,777,216 dense cost entries before allocating them.
- An allocation that fails in the middle of a computation, when the system cannot provide memory the engine asks for, ends the Python process.

## Results and the npm package

The package's tests run the npm package and this package on the same recorded inputs and compare the results:

- `random_directions`, `diagram_wasserstein` and `diagram_bottleneck` give the same bits, and `emd_verify` the same verdicts. These call no host math library.
- The other solvers call the platform's `exp`, `log` and `pow`, whose last bits can differ from those of the WebAssembly build. Their results agree with the npm package's within the tolerances of the npm package's own tests: each value within `tol · max(1, |npm value|)`, with `tol` from 1e-11 (`pairwise_cost`) to 1e-7 (`barycenter`). A different rounding can also change the number of iterations to convergence: the example on [Barycenters](/guides/barycenters/) can take a different number of iterations here than in npm, with the same barycenter to four decimals.
- An error has the corresponding class (table above) and the npm message with this package's names.

## Not in the Python package

- `load`, `unload` and `isLoaded`: there is no WebAssembly module to load.
- `pointCloud`: a point cloud is an `(n, d)` array.
- `GpuSinkhorn`, and `GpuMatmul` and `GpuMatrix` of `@topolab/ot/experimental`: they run on WebGPU, in the npm package only.

## Next

- [Exact OT](/guides/exact-ot/) and [Certificates](/guides/certificates/) for exact plans.
- [Entropic OT on the CPU](/guides/sinkhorn-cpu/) for the options of `sinkhorn`.
- [API reference (Python)](/api/python/) for every function and result class.
