---
title: GPU matrix product (experimental)
description: GpuMatmul and GpuMatrix from @topolab/ot/experimental, f32 matrix products on WebGPU with small products in wasm.
---

:::caution[Experimental]
`GpuMatmul` and `GpuMatrix` are exported from `@topolab/ot/experimental`, not the root, and may change or go away in any release. No solver of the package uses them.
:::

`GpuMatmul` computes f32 matrix products on WebGPU, the building block of a Gromov–Wasserstein gradient. Products of at most `cpuMaxFlops` floating-point operations (2·n·k·m) run in wasm instead, where the GPU round trip would dominate; matrices can stay on the GPU between products.

`GpuMatmul` and `GpuMatrix` are in the npm package only. The Rust crate has an f32 matrix product on the CPU, `linalg::matmul_f32`; the Python package has none.

```js
import { GpuMatmul } from "@topolab/ot/experimental";

// a new device, destroyed by dispose() below (or `using` where supported); create() also loads
// the wasm module for small products (call load(source) first for a custom source)
const mm = await GpuMatmul.create();
try {
  // host arrays in, host array out: C = A · B, A 2×2, B 2×2, row-major
  const A = [1, 2, 3, 4];
  const B = [5, 6, 7, 8];
  const D = [1, 0, 0, 1];
  const C = await mm.multiply(A, B, 2, 2, 2); // Float32Array
  console.log(C); // [19, 22, 43, 50]

  // resident matrices: the intermediate stays on the device
  const a = mm.upload(A, 2, 2);
  const b = mm.upload(B, 2, 2);
  const c = mm.upload(D, 2, 2);
  const ab = mm.product(a, b); // queued, not awaited
  const abc = mm.product(ab, c); // usable in further products at once
  const result = await mm.read(abc); // a host copy, after every product queued before it
  console.log(result); // [19, 22, 43, 50]
} finally {
  mm.dispose();
}
```

## `GpuMatmul`

| Member                                       | What it does                                                                                                                                                                                |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GpuMatmul.create(device?, { cpuMaxFlops })` | Compiles the kernel on `device`, by default a new device with the adapter's largest buffer limits, and loads the wasm module for the small products.                                        |
| `multiply(a, b, n, k, m)`                    | `C = A · B` for row-major host arrays; `Float32Array` inputs skip a conversion. An argument error is a rejection, not a synchronous throw.                                                  |
| `chain(mats, shapes)`                        | `A₁ · A₂ · …` with `shapes[i] = [rows, cols]`; on the GPU the intermediates stay on the device. An argument error is a rejection.                                                           |
| `upload(data, rows, cols)`                   | Copies a row-major matrix to the GPU and returns a `GpuMatrix`.                                                                                                                             |
| `product(a, b, out?)`                        | `A · B` of two matrices on the GPU, into `out` when given (it must be `a.rows × b.cols` and differ from both). Queued, not awaited.                                                         |
| `read(mat)`                                  | A host copy of a matrix on the GPU.                                                                                                                                                         |
| `sync()`                                     | Resolves when every product submitted so far has run on the GPU.                                                                                                                            |
| `dispose()`                                  | Frees the pooled device buffers, and destroys the device if `create` made it (every matrix on it goes with it). Every later call throws or rejects, `sync()` and calls still waiting included; calling it again does nothing. Works with `using`. |

`cpuMaxFlops` defaults to the measured crossover, 2·200³; 0 sends every product to the GPU and `Infinity` every product to wasm. Calls with host arrays run one at a time, because they share pooled buffers.

## `GpuMatrix`

A row-major f32 matrix in GPU memory, made by `upload` or `product`, with `rows` and `cols`. `dispose()` frees it, and `using` frees it at the end of the block. Matrices on a device you passed to `create` are yours to dispose.

## Kernel and accuracy

The WGSL kernel computes a 32 × 64 tile per 64-thread workgroup, 4 × 8 per thread in vec4 accumulators (register tiling [@goto-and-van-de-geijn-2008]); the wasm path is a register-tiled f32 kernel of the Rust core, bit-identical to the naive f32 loop. In f32 the error relative to the largest entry of the product grows about as √k · 2⁻²⁴ with the inner dimension k; on the tested sizes (k up to 300) both paths agreed with an f64 product to within 1e-6 relative to the largest entry. A buffer above the device's limit is a `RangeError` without a code. The product has no reviewed speed measurement, so these docs give no speed for it.
