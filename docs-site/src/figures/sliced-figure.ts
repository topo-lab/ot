/**
 * Pure helpers of the sliced Wasserstein figure (SlicedFigure.tsx): the default clouds, the direction counts
 * the slider offers, the evenly spaced directions of the reference line and the geometry of the two panels.
 * No DOM, no colour.
 */
import { linear, rng } from "./plot.ts";

export interface Pt {
  x: number;
  y: number;
}

/** `n` points of an ellipse-shaped cloud around (cx, cy) with half-axes (rx, ry), from a seeded generator. */
export function cloud(seed: number, n: number, cx: number, cy: number, rx: number, ry: number): Pt[] {
  const r = rng(seed);
  const out: Pt[] = [];
  while (out.length < n) {
    const u = 2 * r() - 1;
    const v = 2 * r() - 1;
    if (u * u + v * v > 1) continue;
    out.push({ x: Math.round((cx + rx * u) * 100) / 100, y: Math.round((cy + ry * v) * 100) / 100 });
  }
  return out;
}

/** Ten points in a wide ellipse (x) and ten in a tall one (y), in the unit square. */
export const X: readonly Pt[] = cloud(3, 10, 0.34, 0.6, 0.24, 0.1);
export const Y: readonly Pt[] = cloud(8, 10, 0.68, 0.42, 0.1, 0.26);

/** Rows for `pointCloud`. */
export function rows(points: readonly Pt[]): number[][] {
  return points.map((p) => [p.x, p.y]);
}

/** The direction counts of the slider: 1, 2, 4, …, 256. */
export const COUNTS: readonly number[] = Array.from({ length: 9 }, (_, k) => 2 ** k);
export const MAX_COUNT = 256;
export const SEEDS = { min: 1, max: 32 } as const;
/** Evenly spaced directions of the reference line. */
export const REFERENCE_COUNT = 720;

/**
 * `count` unit directions at the angles π(k + ½)/count, k = 0 … count − 1, row-major: evenly spaced over a half
 * turn (u and −u give the same projected distance), so their mean of W_p^p is a midpoint rule over the circle.
 */
export function evenDirections(count: number): Float64Array {
  const out = new Float64Array(2 * count);
  for (let k = 0; k < count; k++) {
    const a = (Math.PI * (k + 0.5)) / count;
    out[2 * k] = Math.cos(a);
    out[2 * k + 1] = Math.sin(a);
  }
  return out;
}

/** The plane panel: the unit square in a 300 × 300 view box. */
export const PLANE = { W: 300, H: 300, pad: 14 } as const;
export const px = linear([0, 1], [PLANE.pad, PLANE.W - PLANE.pad]);
export const py = linear([0, 1], [PLANE.H - PLANE.pad, PLANE.pad]);
/** The spokes: one per direction, from the centre of the square, 0.46 long. */
export const SPOKE = { cx: 0.5, cy: 0.5, r: 0.46 } as const;

/** Opacity of a spoke, lower as there are more of them: 0.7 for one, 0.7/√count down to 0.05. */
export function spokeOpacity(count: number): number {
  return Math.max(0.05, 0.7 / Math.sqrt(count));
}

/** The estimate panel: SW_p against the number of directions on a log axis from 1 to 256. */
export const PLOT = { W: 300, H: 300, left: 44, right: 10, top: 14, bottom: 30 } as const;
export const kx = linear([0, Math.log2(MAX_COUNT)], [PLOT.left, PLOT.W - PLOT.right]);
export function countX(k: number): number {
  return kx(Math.log2(k));
}
export function ky(lo: number, hi: number) {
  return linear([lo, hi], [PLOT.H - PLOT.bottom, PLOT.top]);
}

/** Ticks of an axis range from `axisRange`: every 0.05, or every 0.1 when that would give more than seven. */
export function axisTicks(lo: number, hi: number): number[] {
  const step = (hi - lo) / 0.05 > 7 ? 0.1 : 0.05;
  const out: number[] = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + 1e-9; k++) out.push(Math.round(k * step * 100) / 100 + 0);
  return out;
}

/** An axis range around the values: from a multiple of `step` below the least to one above the largest. */
export function axisRange(values: readonly number[], step = 0.05): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) (lo = Math.min(lo, v)), (hi = Math.max(hi, v));
  lo = Math.floor(lo / step) * step;
  hi = Math.ceil(hi / step) * step;
  if (hi <= lo) hi = lo + step;
  return [Math.max(0, lo), hi];
}
