# @topolab/ot

topolab OT is a library for discrete optimal transport that runs in the
browser, in Web Workers and in Node.js; its npm package is `@topolab/ot`. A
Rust core compiled to WebAssembly does the CPU work in f64; a WebGPU kernel
solves entropic problems between point clouds in f32. The TypeScript layer
checks the arguments and passes typed arrays to the engine.

## Install

```
npm install @topolab/ot
```

## Requirements

- Node.js 20 or later, or a browser with WebAssembly SIMD, bulk memory,
  reference types, multi-value and non-trapping float-to-integer conversion
  (first available together in Chrome 96, Firefox 89 and Safari 16.4; the versions actually tested are listed under
  [Platforms tested](https://topolab.ai/ot/docs/concepts/platforms/), and are not minimums).
- WebGPU, only for `GpuSinkhorn` and the experimental `GpuMatmul`. Everything
  else runs on the CPU.
- No runtime dependencies and no bundler for Node: `load()` reads the binary
  from the package's files. In a browser, a bundler that understands
  `new URL(…, import.meta.url)` finds the binary, or you pass its URL to `load`.
- On a page with a Content Security Policy: `'wasm-unsafe-eval'` in
  `script-src` (to compile the WebAssembly), and `worker-src` for a worker's
  script, for example `script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'`.

## Quick start

Call `load()` once, then use the functions. Without an argument it reads
`ot.wasm` next to the package's code: from the file in Node, by `fetch` in a
browser.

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

## What is implemented

Every computation runs in the Rust core (wasm) or, for `GpuSinkhorn` and
`GpuMatmul`, in WGSL on the GPU.

- **Exact optimal transport**: the transportation LP by network simplex, with
  square equal-mass problems up to n = 512 solved first as assignments
  (`emd`), and a check of the LP-duality certificate of a plan (`emdVerify`).
  For totals equal within a relative 1e−9, `emd` rescales the target to
  `b′ = b × Σa / Σb`. It rounds individual masses within 2⁻⁵² Σa of `a`
  and `b′` before balancing the rounded totals. For `a = [1]` and
  `b = [1 + 5e−10]`, the column sum is 1, about 5e−10 below `b` and
  exactly equal to `b′`.
- **Entropic optimal transport**: Sinkhorn on the CPU (`sinkhorn`,
  `sinkhornPlan`) and on WebGPU (`GpuSinkhorn`). The CPU function
  `sinkhornDivergence` returns half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018).
- **Unbalanced transport**: KL-penalised marginals (`sinkhornUnbalanced`, and
  `GpuSinkhorn` with a finite `regM`).
- **Barycenters**: fixed-support entropic barycenters by iterative Bregman
  projection, plain or debiased (`barycenter`).
- **Gromov–Wasserstein**: entropic, between two spaces given by symmetric
  structure matrices (`entropicGromovWasserstein`).
- **One-dimensional and sliced Wasserstein**: the closed form on the line and
  its average over projections (`wasserstein1d`, `slicedWasserstein`), with
  seeded directions (`randomDirections`).
- **Persistence-diagram distances**: exact Wasserstein and bottleneck distances
  with an optimal matching (`diagramWasserstein`, `diagramBottleneck`).
- **Cost matrices**: squared Euclidean, Euclidean and Minkowski
  (`pairwiseCost`).

Stable means part of the API that the package intends to keep: a change to it
is listed in the changelog. Experimental means it may change or go away in any
release. `entropicGromovWasserstein` and `barycenter`'s `debiased: true` are
experimental and are exported from the root, while the
`@topolab/ot/experimental` entry holds the GPU matrix product only.

## Links

- [Documentation](https://topolab.ai/ot/docs/)
- [API reference](https://topolab.ai/ot/docs/api/js/)
- [Performance](https://topolab.ai/ot/docs/concepts/performance/)
- [Playground](https://topolab.ai/ot/playground)
- [Licences](https://topolab.ai/licenses/)

## Security

Please report vulnerabilities privately, by email to security@topolab.ai.

## Licence

MIT, © topolab. The full notices and licence texts are in the package's
`THIRD_PARTY_LICENSES.md`, which ships in `node_modules/@topolab/ot/`, and at
[topolab.ai/licenses/](https://topolab.ai/licenses/).
