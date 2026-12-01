---
title: Persistence-diagram distances
description: Exact Wasserstein and bottleneck distances between two persistence diagrams of one homology dimension, with an optimal matching.
---

`diagramWasserstein(D, E, { order, internalP })` and `diagramBottleneck(D, E)` compute exact distances between two persistence diagrams of one homology dimension, with an optimal matching. A point may be matched to another diagram's point or to the diagonal.

```js
import * as ot from "@topolab/ot";

await ot.load();

const D = [0, 1, 0.2, 0.5]; // two pairs: (0, 1) and (0.2, 0.5)
const E = [0, 0.8, 0.3, 0.6];
console.log(ot.diagramWasserstein(D, E, { order: 2 }).distance.toFixed(6)); // '0.223607'
console.log(ot.diagramBottleneck(D, E).distance.toFixed(6)); // '0.200000'
console.log(ot.diagramBottleneck(D, E).matching); // [0, 0, 1, -1, -1, 1]
```

```python title="Python"
import numpy as np
import topolab_ot as ot

D = np.array([[0.0, 1.0], [0.2, 0.5]])  # two (birth, death) points
E = np.array([[0.0, 0.8], [0.3, 0.6]])
print(f"{ot.diagram_wasserstein(D, E, order=2).distance:.6f}")  # 0.223607
print(f"{ot.diagram_bottleneck(D, E).distance:.6f}")  # 0.200000
print(ot.diagram_bottleneck(D, E).matching.tolist())  # [[0, 0], [1, -1], [-1, 1]]
```

```rust title="Rust"
use topolab_ot::persistence::{bottleneck, wasserstein};

fn main() -> Result<(), topolab_ot::OtError> {
    let d = [0.0, 1.0, 0.2, 0.5]; // two points: (0, 1) and (0.2, 0.5)
    let e = [0.0, 0.8, 0.3, 0.6];
    println!("{:.6}", wasserstein(&d, &e, 2.0, f64::INFINITY)?.distance); // 0.223607
    let b = bottleneck(&d, &e)?;
    println!("{:.6}", b.distance); // 0.200000
    println!("{:?}", b.matching); // [(Some(0), Some(0)), (Some(1), None), (None, Some(1))]
    Ok(())
}
```

## Input

Each diagram is a flat `[birth, death, …]` array of the pairs of one homology dimension. `death = Infinity` marks an essential point. The diagrams can come from `@topolab/tda` (for example `ripsPersistence`, `alphaPersistence` or `cechPersistence`, each returning `pairs` per dimension), which exports the same two functions from the same code.

## `diagramWasserstein`

The exact Wasserstein distance of order q between diagrams [@mileyko-mukherjee-and-harer-2011], with an `L_p` ground metric between points.

- `order` (q) is required, finite and at least 1, because libraries differ: GUDHI defaults to 1, Dionysus and giotto-tda to 2.
- `internalP` (p) is the ground metric, at least 1 or `Infinity`; the default `Infinity` is GUDHI's.
- The finite points are solved exactly as a diagonal-augmented transport problem by network simplex. Its dense cost matrix has `(n + 1)(m + 1)` entries; above 16,777,216 entries (128 MiB of f64 costs, about 4,096 finite points per side) the call throws a `RangeError` without a code, before the matrix is allocated, whose message gives the count and the limit and says to use fewer points or `diagramBottleneck`. Diagrams with only essential points, or with points on one side only, do not build that matrix.
- Distances between points and to the diagonal are computed without overflow or underflow wherever they are representable, so very large or very small coordinates keep their optimal matching.
- The distance is returned only when the powers it is summed from are representable as doubles. A distance to the power `order` that overflows, or a sum of powers below 2⁻⁹⁴⁰ while the diagrams differ, throws a `RangeError` that says which. Because `W_q(kD, kE) = k · W_q(D, E)`, scaling the diagrams (down for an overflow, up for an underflow) or a lower `order` brings the powers into range.
- Both packages run the same code, with musl's `pow` for the powers, so `diagramWasserstein` gives the same bits and the same matching as `@topolab/tda`'s.

## `diagramBottleneck`

The exact bottleneck distance with the L∞ ground metric [@edelsbrunner-and-harer-2010], by threshold matching with a geometric neighbour oracle [@efrat-itai-and-katz-2001] and diagonal reduction, a k-d tree with deletions and exact search after bisection [@kerber-morozov-and-nigmetov-2017].

Distances between finite points and to the diagonal never overflow. A finite distance that a double cannot hold, between matched essential points about `1e308` apart, throws the same `RangeError` as `diagramWasserstein` (`a distance overflows: scale the diagrams down`), so `Infinity` always means unmatched essential parts.

## The result

Both return `{ distance, matching }`:

- `distance` is `Infinity` only when the essential parts cannot be matched: essential points are matched only among their own kind, by their finite coordinate, and different counts give `Infinity`, as in GUDHI and Hera.
- `matching` is `[i0, j0, i1, j1, …]`, indices of points of `D` and `E`, with `-1` for the diagonal. It is empty when `distance` is `Infinity`.

## Accuracy

`W_q` agrees with GUDHI `wasserstein_distance` (POT exact) to 1e-12 relative, and the bottleneck distance with GUDHI `bottleneck_distance(e=0)` and Hera (δ = 0) to 4 ulp, on the package's fixtures; brute force over partial matchings and the metric axioms (property tests) are further checks.
