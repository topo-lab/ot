---
title: 1-D and sliced Wasserstein
description: The closed form of optimal transport on the line, and its average over projections in R^d.
---

On the line, optimal transport has a closed form: the monotone coupling, computed by a sorted quantile merge [@villani-2003, Thm. 2.18], with no iteration and no ε. Sliced Wasserstein extends it to R^d by averaging over one-dimensional projections [@rabin-et-al-2011; @bonneel-et-al-2015].

```js
import { load, wasserstein1d, slicedWasserstein, randomDirections, pointCloud } from "@topolab/ot";

await load();

// 1-D samples, weights optional (uniform by default)
// W_1^1 (p = 1 by default) and W_2^2 (p = 2):
console.log(wasserstein1d([0, 1, 2], [0.5, 1.5])); // 0.5
console.log(wasserstein1d([0, 1, 2], [0.5, 1.5], { p: 2 })); // 0.25

// point clouds in R^d, projected onto unit directions
const x = pointCloud([
  [0, 0],
  [1, 0],
]);
const y = pointCloud([
  [0, 1],
  [1, 1],
]);
const projections = randomDirections(64, 2, { seed: 42 }); // 64 unit directions, reproducible
// W_2 over those directions (p = 2 by default):
console.log(slicedWasserstein(x, y, { projections }).toFixed(6)); // '0.654093'
```

```python title="Python"
import numpy as np
import topolab_ot as ot

# 1-D samples, weights optional (uniform by default)
# W_1^1 (p = 1 by default) and W_2^2 (p = 2):
print(ot.wasserstein_1d([0, 1, 2], [0.5, 1.5]))  # 0.5
print(ot.wasserstein_1d([0, 1, 2], [0.5, 1.5], p=2))  # 0.25

# point clouds in R^d, projected onto unit directions
x = np.array([[0.0, 0.0], [1.0, 0.0]])
y = np.array([[0.0, 1.0], [1.0, 1.0]])
projections = ot.random_directions(64, 2, seed=42)  # 64 unit directions, reproducible
# W_2 over those directions (p = 2 by default):
print(f"{ot.sliced_wasserstein(x, y, projections=projections):.6f}")  # 0.654093
```

```rust title="Rust"
use topolab_ot::directions::random_directions;
use topolab_ot::one_d::{sliced_wasserstein, wasserstein_1d};

fn main() -> Result<(), topolab_ot::OtError> {
    // the weights are required; they are normalised internally
    let (s, t) = ([0.0, 1.0, 2.0], [0.5, 1.5]);
    println!("{}", wasserstein_1d(&s, &t, &[1.0; 3], &[1.0; 2], 1.0)?); // 0.5
    println!("{}", wasserstein_1d(&s, &t, &[1.0; 3], &[1.0; 2], 2.0)?); // 0.25

    // two points in the plane each, row-major
    let x = [0.0, 0.0, 1.0, 0.0];
    let y = [0.0, 1.0, 1.0, 1.0];
    let projections = random_directions(64, 2, 42)?; // 64 × 2, row-major
    let sw = sliced_wasserstein(&x, &y, 2, &[0.5; 2], &[0.5; 2], &projections, 2.0)?;
    println!("{sw:.6}"); // 0.654093
    Ok(())
}
```

## `wasserstein1d(x, y, { a, b, p })`

Returns `W_p^p`, the optimal cost for the ground cost `|x − y|^p`: the p-th power of the distance, as POT's `wasserstein_1d` returns it. Take the p-th root for `W_p`.

- `p` is finite and at least 1; the default is 1.
- `a` and `b` are the weights of `x` and `y`, uniform when omitted. They are normalised internally, so any positive total works and the totals need not match.
- Time is O((n + m) log(n + m)) and memory linear in n + m.
- The quantile merge keeps every positive representable residual mass; a small mass can still carry a large cost across a distant gap in the support.

## `slicedWasserstein(x, y, { projections, a, b, p })`

Returns `W_p`, the p-th root of the mean of `W_p^p` over the supplied directions, as POT's `sliced_wasserstein_distance` returns it: a distance, not its p-th power.

- `projections` is required: `count × d` unit directions, row-major, from [`randomDirections`](/guides/random-directions/) or your own. The directions determine the approximation.
- `x` and `y` are point clouds of the same dimension `d`; `a` and `b` default to uniform and are normalised internally.
- `p` is finite and at least 1; the default is 2.
- Directions are processed one at a time, and the costs are averaged without first forming an overflowing sum.

## Input sizes

These are the largest successful calls of a doubling ladder (60-second budget, uniform data) on the machine described under [Platforms tested](/concepts/platforms/), not guaranteed limits:

| Call                                                                            | Node 24, Chrome, WebKit | Next size                  |
| ------------------------------------------------------------------------------- | ----------------------: | -------------------------- |
| `wasserstein1d`, two uniform samples in [0, 1], p = 1                           |     67,108,864 per side | `TOO_LARGE` at 134,217,728 |
| `slicedWasserstein`, two uniform clouds in [0, 1]², p = 2, four axis directions |     33,554,432 per side | `TOO_LARGE` at 67,108,864  |

## Accuracy

On the package's committed fixtures, results agree with POT `wasserstein_1d` and `sliced_wasserstein_distance` to less than 1e-7 in absolute value, and the 1-D results with exact EMD on 1-D inputs.
