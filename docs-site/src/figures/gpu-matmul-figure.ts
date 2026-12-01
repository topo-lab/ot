/**
 * Pure helpers of the GPU matrix product figure (GpuMatmulFigure.tsx): the sizes and cpuMaxFlops settings
 * offered, the random f32 matrices, the f64 reference product, the path rule of `multiply` and the errors the
 * figure reports. No DOM, no colour, no package.
 */
import { rng } from "./plot.ts";

/** The sizes offered, n = k = m. */
export const SIZES = [64, 160, 256] as const;
export type Size = (typeof SIZES)[number];
export const DEFAULT_SIZE: Size = 256;

/** GpuMatmul's default cpuMaxFlops (gpu/matmul.ts): the measured crossover 2·200³. */
export const DEFAULT_CPU_MAX_FLOPS = 2 * 200 ** 3;

/** The cpuMaxFlops settings offered: the default, 0 (every product on the GPU), Infinity (every product in wasm). */
export const MODES = ["default", "zero", "infinity"] as const;
export type Mode = (typeof MODES)[number];

/** The `create` options of a setting (none for the default). */
export function createOptions(mode: Mode): { cpuMaxFlops?: number } {
  if (mode === "zero") return { cpuMaxFlops: 0 };
  if (mode === "infinity") return { cpuMaxFlops: Infinity };
  return {};
}

/** cpuMaxFlops in effect for a setting. */
export function cpuMaxFlopsOf(mode: Mode): number {
  return createOptions(mode).cpuMaxFlops ?? DEFAULT_CPU_MAX_FLOPS;
}

/** Floating-point operations of an n × k by k × m product. */
export function flops(n: number, k: number, m: number): number {
  return 2 * n * k * m;
}

/** Where `multiply` runs (gpu/matmul.ts): in wasm when 2·n·k·m ≤ cpuMaxFlops, on the GPU otherwise. */
export function multiplyPath(n: number, k: number, m: number, cpuMaxFlops: number): "wasm" | "webgpu" {
  return flops(n, k, m) <= cpuMaxFlops ? "wasm" : "webgpu";
}

/** A rows × cols matrix of uniform entries in [0, 1), rounded to f32 as the GPU holds them. */
export function randomMatrix(seed: number, rows: number, cols: number): Float32Array {
  const g = rng(seed);
  const out = new Float32Array(rows * cols);
  for (let i = 0; i < out.length; i++) out[i] = g();
  return out;
}

/** The f64 product of row-major A (n × k) and B (k × m), the reference of the errors. */
export function productF64(A: ArrayLike<number>, B: ArrayLike<number>, n: number, k: number, m: number): Float64Array {
  const C = new Float64Array(n * m);
  for (let i = 0; i < n; i++)
    for (let p = 0; p < k; p++) {
      const a = A[i * k + p]!;
      const row = i * m;
      const brow = p * m;
      for (let j = 0; j < m; j++) C[row + j]! += a * B[brow + j]!;
    }
  return C;
}

/** The largest |v|. */
export function maxAbs(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s = Math.max(s, Math.abs(v[i]!));
  return s;
}

/** max |C − D| relative to the largest |entry| of `scale`. */
export function relDiff(C: ArrayLike<number>, D: ArrayLike<number>, scale: ArrayLike<number>): number {
  let d = 0;
  for (let i = 0; i < C.length; i++) d = Math.max(d, Math.abs(C[i]! - D[i]!));
  return d / maxAbs(scale);
}

/** The f32 error scale of the guide: √k · 2⁻²⁴. */
export function f32Scale(k: number): number {
  return Math.sqrt(k) * 2 ** -24;
}

/** Range of the entries, for the heatmap's shading. */
export function range(v: ArrayLike<number>): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < v.length; i++) (lo = Math.min(lo, v[i]!)), (hi = Math.max(hi, v[i]!));
  return [lo, hi];
}

/** Opacity of an entry in the heatmap: 0.05 at the least entry, 0.9 at the largest. */
export function shade(v: number, lo: number, hi: number): number {
  if (!(hi > lo)) return 0.05;
  return 0.05 + (0.85 * (v - lo)) / (hi - lo);
}

/** 33554432 → "33,554,432"; Infinity → "Infinity". */
export function grouped(v: number): string {
  return Number.isFinite(v) ? v.toLocaleString("en-US") : "Infinity";
}
