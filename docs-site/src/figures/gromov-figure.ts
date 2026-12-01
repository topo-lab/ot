/**
 * Pure helpers of the Gromov–Wasserstein figure (GromovFigure.tsx): the source shape, its reflected, rotated
 * and stretched copy, the solver settings, the reading of a plan into colours and matches, and the geometry of
 * the two panels. No DOM; colours are theme variables mixed with `color-mix`.
 */
import { linear } from "./plot.ts";

export interface Pt {
  x: number;
  y: number;
}

/** Ten points along a hook, centred on their mean: no two pairwise-distance profiles alike. */
const HOOK: readonly [number, number][] = [
  [0.1, 0.2],
  [0.22, 0.28],
  [0.34, 0.33],
  [0.46, 0.36],
  [0.58, 0.42],
  [0.66, 0.52],
  [0.7, 0.64],
  [0.66, 0.76],
  [0.56, 0.8],
  [0.3, 0.7],
];
const CX = HOOK.reduce((s, p) => s + p[0], 0) / HOOK.length;
const CY = HOOK.reduce((s, p) => s + p[1], 0) / HOOK.length;
export const SOURCE: readonly Pt[] = HOOK.map(([x, y]) => ({ x: x - CX, y: y - CY }));
export const N = SOURCE.length;

/** The rotation of the copy, in radians (distances do not depend on it; it only places the copy). */
export const ANGLE = 2.8;

/** The target: the source stretched by `stretch` along x, reflected in the x-axis, then rotated by ANGLE. */
export function target(stretch: number, source: readonly Pt[] = SOURCE): Pt[] {
  const c = Math.cos(ANGLE);
  const s = Math.sin(ANGLE);
  return source.map((p) => {
    const u = p.x * stretch;
    const v = -p.y;
    return { x: u * c - v * s, y: u * s + v * c };
  });
}

export const STRETCH = { min: 1, max: 2, step: 0.05 } as const;
export const REGS = [0.002, 0.005, 0.01, 0.02] as const;
export type Reg = (typeof REGS)[number];
export const DEFAULT_REG: Reg = 0.005;
/** Outer tolerance and budget: every setting the figure offers converges within it. */
export const TOL = 1e-6;
export const MAX_ITER = 300;

/** Uniform weights 1/n. */
export function uniform(n: number): number[] {
  return new Array<number>(n).fill(1 / n);
}

/** Rows for `pointCloud`. */
export function rows(points: readonly Pt[]): number[][] {
  return points.map((p) => [p.x, p.y]);
}

/** A stretch as the slider sets it: rounded to the step and kept in range. */
export function snapStretch(v: number): number {
  const k = Math.round((v - STRETCH.min) / STRETCH.step);
  return Math.min(Math.max(STRETCH.min + k * STRETCH.step, STRETCH.min), STRETCH.max);
}

/** Position of source point i along the hook, in [0, 1]: its colour. */
export function sourceHue(i: number, n = N): number {
  return n === 1 ? 0 : i / (n - 1);
}

/** The plan-weighted mean of the source hues sent to each target point: Σ_i P_ij t_i / Σ_i P_ij. */
export function targetHues(plan: ArrayLike<number>, n: number, m: number): number[] {
  const out: number[] = [];
  for (let j = 0; j < m; j++) {
    let mass = 0;
    let t = 0;
    for (let i = 0; i < n; i++) {
      mass += plan[i * m + j]!;
      t += plan[i * m + j]! * sourceHue(i, n);
    }
    out.push(mass > 0 ? t / mass : 0);
  }
  return out;
}

/** For each target point, the source point that sends it the most mass. */
export function largestSender(plan: ArrayLike<number>, n: number, m: number): number[] {
  const out: number[] = [];
  for (let j = 0; j < m; j++) {
    let best = 0;
    for (let i = 1; i < n; i++) if (plan[i * m + j]! > plan[best * m + j]!) best = i;
    out.push(best);
  }
  return out;
}

/** How many source points send their largest mass to their own copy (target i for source i). */
export function ownCopies(plan: ArrayLike<number>, n: number): number {
  let k = 0;
  for (let i = 0; i < n; i++) {
    let best = 0;
    for (let j = 1; j < n; j++) if (plan[i * n + j]! > plan[i * n + best]!) best = j;
    if (best === i) k++;
  }
  return k;
}

/**
 * A colour for a hue t in [0, 1] along the theme's three homology hues: --h0 at 0, --h1 at 0.5, --h2 at 1,
 * mixed in oklab between neighbours.
 */
export function hueColor(t: number): string {
  const c = Math.min(Math.max(t, 0), 1);
  const [a, b, f] = c <= 0.5 ? ["--h0", "--h1", c / 0.5] : ["--h1", "--h2", (c - 0.5) / 0.5];
  return `color-mix(in oklab, var(${a}) ${Math.round((1 - f) * 100)}%, var(${b}))`;
}

/**
 * Both panels: the box X × Y, holding the source and the copy at every stretch, at one scale in a view box
 * PANEL.W wide.
 */
export const X_RANGE = [-0.48, 0.6] as const;
export const Y_RANGE = [-0.55, 0.42] as const;
const PAD = 14;
const UNIT = (300 - 2 * PAD) / (X_RANGE[1] - X_RANGE[0]);
export const PANEL = { W: 300, H: Math.round((Y_RANGE[1] - Y_RANGE[0]) * UNIT + 2 * PAD), pad: PAD } as const;
export const gx = linear(X_RANGE, [PAD, PANEL.W - PAD]);
export const gy = linear(Y_RANGE, [PAD + (Y_RANGE[1] - Y_RANGE[0]) * UNIT, PAD]);

/** An SVG polyline through the points in order. */
export function polyline(points: readonly Pt[]): string {
  return points.map((p, i) => `${i === 0 ? "M" : "L"}${gx(p.x).toFixed(1)},${gy(p.y).toFixed(1)}`).join("");
}

/**
 * Where to put each point's label, in view-box units: 13 px from the point along the normal of the path
 * (through its neighbours), on the side away from the shape's centroid.
 */
export function labelOffsets(points: readonly Pt[], dist = 13): { dx: number; dy: number }[] {
  const n = points.length;
  const cx = points.reduce((s, p) => s + p.x, 0) / n;
  const cy = points.reduce((s, p) => s + p.y, 0) / n;
  return points.map((p, i) => {
    const a = points[Math.max(i - 1, 0)]!;
    const b = points[Math.min(i + 1, n - 1)]!;
    // In view-box orientation (y down).
    const tx = b.x - a.x;
    const ty = -(b.y - a.y);
    const len = Math.hypot(tx, ty) || 1;
    let nx = -ty / len;
    let ny = tx / len;
    if (nx * (p.x - cx) + ny * -(p.y - cy) < 0) {
      nx = -nx;
      ny = -ny;
    }
    return { dx: nx * dist, dy: ny * dist };
  });
}
