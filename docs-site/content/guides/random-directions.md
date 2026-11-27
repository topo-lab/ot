---
title: Reproducible directions (randomDirections)
description: Seeded unit directions on the sphere, reproducible bit for bit from the seed, for sliced Wasserstein.
---

`randomDirections(count, d, { seed })` returns `count` unit directions in `d` dimensions, uniform on the sphere, as a `count × d` row-major `Float64Array`: the `projections` that [`slicedWasserstein`](/guides/one-d-and-sliced/) takes. A seed gives the same bits on every host.

```js
import { load, pointCloud, randomDirections, slicedWasserstein } from "@topolab/ot";

await load();

const x = pointCloud([
  [0, 0, 0],
  [1, 0, 0],
]);
const y = pointCloud([
  [0, 1, 0],
  [1, 1, 0],
]);
const projections = randomDirections(128, 3, { seed: 7 }); // 128 × 3
const sw = slicedWasserstein(x, y, { projections });
console.log(sw.toFixed(6)); // '0.627922'

console.log(randomDirections(2, 3, { seed: 42 }).length); // 6
```

## Arguments

- `count` and `d` are integers from 1 to 2³² − 1, with `count · d` at most 2³¹ − 1.
- `seed` is any safe integer, taken modulo 2³²; the default is 1. Seeds that differ by a multiple of 2³² give the same stream.

## Method

- The generator is xoshiro128** [@blackman-and-vigna-2021], seeded by SplitMix with the 32-bit MurmurHash3 finaliser [@steele-lea-and-flood-2014].
- Disc points are drawn by rejection from pairs of 32-bit outputs scaled to [−1, 1).
- d = 1 gives ±1; d = 2 normalises a uniform point of the unit disc; d = 3 maps it to the sphere by the disc-to-sphere map [@marsaglia-1972]; d ≥ 4 normalises standard normals from the polar method [@marsaglia-and-bray-1964].
- The logarithm of the polar method is fdlibm's (`e_log.c` [@sun-microsystems-1993], translated to Rust), not the host's `Math.log`, which V8 computes differently on arm64 than on x86-64. So the output does not depend on the host's logarithm: a seed gives the same bits wherever it runs.

## What was checked

The output matches a recorded output bit for bit, and the reference xoshiro128** stream. Agreement between hosts was checked on arm64 against a recording made on x86-64, not on every platform.
