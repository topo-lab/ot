/**
 * Pure helpers of the unbalanced figure (UnbalancedFigure.tsx): two histograms with different totals, a on
 * the 18 bins of [0, 0.6] and b on the 30 bins of [0, 1], the ρ (regM) values of the slider, the plan's
 * marginals and the mass it moves to the far bump, and the geometry of the plan with its two histograms.
 * No DOM, no colour.
 */
import { linear } from "./plot.ts";

/** The bin centres: 30 bins of [0, 1] for b, the first 18 of them (up to 0.6) for a. */
export const BINS = 30;
export const SRC_BINS = 18;
export const XS: readonly number[] = Array.from({ length: BINS }, (_, i) => (i + 0.5) / BINS);
export const XS_A: readonly number[] = XS.slice(0, SRC_BINS);

function bump(x: number, mu: number, sigma: number): number {
  return Math.exp(-0.5 * ((x - mu) / sigma) ** 2);
}

function scaled(v: readonly number[], total: number): number[] {
  const s = v.reduce((p, q) => p + q, 0);
  return v.map((x) => (x * total) / s);
}

/** a: one bump at 0.25, total mass 1. */
export const A: readonly number[] = scaled(
  XS_A.map((x) => bump(x, 0.25, 0.07)),
  1,
);

/** b: a bump at 0.35 and a smaller one far away at 0.82, total mass 1.5. */
export const B: readonly number[] = scaled(
  XS.map((x) => bump(x, 0.35, 0.07) + 0.6 * bump(x, 0.82, 0.05)),
  1.5,
);

/** The far bump: the target bins right of this x. */
export const FAR_FROM = 0.6;

/** ε, fixed. */
export const REG = 0.005;

/** The ρ (regM) values of the slider, 1, 2, 5 per decade from 0.001 to 10. */
export const RHOS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10] as const;
export const INITIAL_RHO_INDEX = 6; // ρ = 0.1

/** Rows for `pointCloud`: each bin centre as a 1-D point. */
export function binRows(xs: readonly number[]): number[][] {
  return xs.map((x) => [x]);
}

/** Row sums, column sums and the mass sent to target bins right of `FAR_FROM`, of a dense SRC_BINS × BINS plan. */
export function readPlan(P: ArrayLike<number>): { rows: Float64Array; cols: Float64Array; far: number; total: number } {
  const n = SRC_BINS;
  const m = BINS;
  const rows = new Float64Array(n);
  const cols = new Float64Array(m);
  let far = 0;
  let total = 0;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      const p = P[i * m + j]!;
      rows[i] += p;
      cols[j] += p;
      total += p;
      if (XS[j]! > FAR_FROM) far += p;
    }
  return { rows, cols, far, total };
}

/**
 * The panel: the plan as an 18 × 30 matrix (sources down, targets across, both on the scale of x), with
 * a's histogram to its left (bars pointing left) and b's above it (bars pointing up).
 */
const W = 360;
const HIST = 64;
const GAP = 4;
const RIGHT = 8;
export const CELL = (W - HIST - GAP - RIGHT) / BINS;
export const MAT = { x0: HIST + GAP, y0: HIST + GAP, w: CELL * BINS, h: CELL * SRC_BINS } as const;
export const LAYOUT = { W, H: HIST + GAP + CELL * SRC_BINS + 20, hist: HIST, gap: GAP } as const;

/** Bar length for a bin mass: the largest of a and b fills the strip. */
export const BAR_MAX = Math.max(...A, ...B);
export const bar = linear([0, BAR_MAX], [0, LAYOUT.hist - 4]);

/** The opacity of a plan cell: 0.9 at 0.06 (about the largest entry over the slider), linear below. */
export function cellOpacity(p: number): number {
  return Math.min(0.9, Math.max(0, (0.9 * p) / 0.06));
}

/** A step outline of bin values along the matrix edge. `side` "left": bars point left; "top": up. */
export function stepPath(values: ArrayLike<number>, side: "left" | "top"): string {
  let d = "";
  for (let k = 0; k < values.length; k++) {
    const len = bar(values[k]!);
    const s0 = (side === "left" ? MAT.y0 : MAT.x0) + k * CELL;
    const s1 = s0 + CELL;
    if (side === "left") {
      const x = MAT.x0 - LAYOUT.gap - len;
      d += `${k ? "L" : "M"}${x.toFixed(2)},${s0.toFixed(2)}L${x.toFixed(2)},${s1.toFixed(2)}`;
    } else {
      const y = MAT.y0 - LAYOUT.gap - len;
      d += `${k ? "L" : "M"}${s0.toFixed(2)},${y.toFixed(2)}L${s1.toFixed(2)},${y.toFixed(2)}`;
    }
  }
  return d;
}

/** A short label of a ρ value. */
export function rhoLabel(r: number): string {
  return String(r);
}
