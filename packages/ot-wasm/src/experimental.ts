/**
 * `@topolab/ot-wasm/experimental`: APIs that may change or go away in any
 * release.
 *
 * `GpuMatmul` multiplies f32 matrices on WebGPU, in wasm when a product is
 * too small to repay the GPU round trip (gpu/matmul.ts, ADR-013). No solver
 * in this package uses it.
 *
 * @packageDocumentation
 */
export { GpuMatmul, GpuMatrix } from "../gpu/matmul.js";
export type { GpuMatmulOptions } from "../gpu/matmul.js";
