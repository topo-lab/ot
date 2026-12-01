/**
 * Pure helpers of the 1-D Wasserstein figure (Wasserstein1dFigure.tsx): the default samples, the shift sweep,
 * the monotone coupling the figure draws (derived here, its cost checked against `wasserstein1d` in the
 * integration test) and the geometry of the two panels. No DOM, no colour.
 */
import { clamp, linear, round } from "./plot.ts";

/** Five values of x and four of y in [0, 1], uniform weights (the coupling splits mass). */
export const INITIAL_X: readonly number[] = [0.08, 0.2, 0.37, 0.55, 0.62];
export const INITIAL_Y: readonly number[] = [0.3, 0.52, 0.78, 0.9];

/** The exponents offered. */
export const PS = [1, 2] as const;
export type P = (typeof PS)[number];

/** The shift t of y: the slider's range and step, and the sweep the curve is computed on. */
export const SHIFT = { min: -0.5, max: 0.5, step: 0.01 } as const;
export const SWEEP_COUNT = 101;

/** The `SWEEP_COUNT` shifts of the curve, from SHIFT.min to SHIFT.max, rounded to the slider's step. */
export function sweep(): number[] {
  return Array.from({ length: SWEEP_COUNT }, (_, k) => round(SHIFT.min + ((SHIFT.max - SHIFT.min) * k) / (SWEEP_COUNT - 1)));
}

/** y shifted by t. */
export function shifted(y: readonly number[], t: number): number[] {
  return y.map((v) => v + t);
}

/** A dragged or keyed value, rounded to 0.01 and kept in [0, 1]. */
export function clampValue(v: number): number {
  return round(clamp(v, 0, 1));
}

/** One piece of the coupling: `mass` from x[i] to y[j] (original indices). */
export interface Piece {
  i: number;
  j: number;
  mass: number;
}

/**
 * The monotone (quantile) coupling of x and y with weights a and b (uniform when omitted, normalised): both
 * samples sorted, the cumulative masses merged, each overlap of a quantile interval of x with one of y a piece.
 */
export function monotoneCoupling(x: readonly number[], y: readonly number[], a?: readonly number[], b?: readonly number[]): Piece[] {
  const wa = a ?? x.map(() => 1);
  const wb = b ?? y.map(() => 1);
  const sa = wa.reduce((s, v) => s + v, 0);
  const sb = wb.reduce((s, v) => s + v, 0);
  const ix = x.map((_, i) => i).sort((p, q) => x[p]! - x[q]! || p - q);
  const iy = y.map((_, j) => j).sort((p, q) => y[p]! - y[q]! || p - q);
  const out: Piece[] = [];
  let p = 0;
  let q = 0;
  let ra = wa[ix[0]!]! / sa;
  let rb = wb[iy[0]!]! / sb;
  while (p < ix.length && q < iy.length) {
    const m = Math.min(ra, rb);
    if (m > 0) out.push({ i: ix[p]!, j: iy[q]!, mass: m });
    ra -= m;
    rb -= m;
    // the side whose remaining mass is (numerically) used up moves on; at the last value the other side ends too
    if (ra <= rb) {
      p++;
      if (p < ix.length) ra = wa[ix[p]!]! / sa;
    } else {
      q++;
      if (q < iy.length) rb = wb[iy[q]!]! / sb;
    }
  }
  return out;
}

/** Σ mass · |x_i − y_j|^p of a coupling. */
export function couplingCost(pieces: readonly Piece[], x: readonly number[], y: readonly number[], p: number): number {
  return pieces.reduce((s, c) => s + c.mass * Math.abs(x[c.i]! - y[c.j]!) ** p, 0);
}

/** Mean of a sample (uniform weights). */
export function mean(v: readonly number[]): number {
  return v.reduce((s, x) => s + x, 0) / v.length;
}

/** The line panel: x on the upper line, y + t on the lower one, over [−0.5, 1.5]. */
export const LINE = { W: 300, H: 170, pad: 14, top: 52, bottom: 128 } as const;
export const lx = linear([SHIFT.min, 1 + SHIFT.max], [LINE.pad, LINE.W - LINE.pad]);

/** The curve panel: W_p^p against t. */
export const CURVE = { W: 300, H: 170, left: 40, right: 10, top: 14, bottom: 30 } as const;
export const cx = linear([SHIFT.min, SHIFT.max], [CURVE.left, CURVE.W - CURVE.right]);
export function cy(max: number) {
  return linear([0, max], [CURVE.H - CURVE.bottom, CURVE.top]);
}

/** A round upper bound of the curve's axis: the next of 0.1, 0.2, 0.25, 0.5 times a power of ten above `v`. */
export function niceMax(v: number): number {
  if (!(v > 0)) return 1;
  const e = 10 ** Math.floor(Math.log10(v));
  for (const k of [1, 2, 2.5, 5, 10]) if (k * e >= v) return k * e;
  return 10 * e;
}

/** An SVG path through the points (sx(t_k), sy(w_k)). */
export function pathOf(ts: readonly number[], ws: readonly number[], sx: (v: number) => number, sy: (v: number) => number): string {
  return ts.map((t, k) => `${k ? "L" : "M"}${sx(t).toFixed(2)},${sy(ws[k]!).toFixed(2)}`).join("");
}

/** Stroke width of a coupling piece: 3 px per 1/5 of the mass. */
export function pieceWidth(mass: number): number {
  return 15 * mass;
}

/** Which value a pointer at view-box (x, y) grabs: the nearest one on the nearer line, within 18 px. */
export function nearestValue(
  x: readonly number[],
  y: readonly number[],
  t: number,
  vx: number,
  vy: number,
): { side: "x" | "y"; index: number } | null {
  const side = Math.abs(vy - LINE.top) <= Math.abs(vy - LINE.bottom) ? "x" : "y";
  const vals = side === "x" ? x : shifted(y, t);
  let best: { side: "x" | "y"; index: number } | null = null;
  let bestD = 18;
  vals.forEach((v, index) => {
    const d = Math.abs(lx(v) - vx);
    if (d <= bestD) {
      bestD = d;
      best = { side, index };
    }
  });
  return best;
}
