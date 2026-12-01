/**
 * Pure helpers of the Sinkhorn figure (SinkhornFigure.tsx): the problem (the Exact OT figure's clouds with
 * uniform weights), the ε values of the slider and of the cost sweep, and the geometry of the plan matrix
 * and the cost plot. No DOM, no colour.
 */
import { INITIAL_X, INITIAL_Y, WEIGHTS } from "./exact-ot-figure.ts";
import { linear, logValue } from "./plot.ts";

/** Five sources and five targets with uniform weights, the squared euclidean cost. */
export const PROBLEM = {
  X: INITIAL_X,
  Y: INITIAL_Y,
  a: WEIGHTS.uniform.a,
  b: WEIGHTS.uniform.b,
} as const;

/** The ε (reg) values of the slider, roughly 1, 1.5, 2, 3, 5, 7 per decade, from 0.003 to 1. */
export const EPSILONS = [0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1] as const;

/** The slider starts at ε = 0.05, the guide's example. */
export const INITIAL_EPS_INDEX = 7;

/** The ε values of the cost sweep: 41, log-spaced over the slider's range. */
export const SWEEP: readonly number[] = Array.from({ length: 41 }, (_, k) => logValue(k / 40, EPSILONS[0], EPSILONS[EPSILONS.length - 1]!));

/** ⟨a bᵀ, M⟩, the cost of the independent plan that Sinkhorn's plan tends to as ε grows. */
export function productCost(a: readonly number[], b: readonly number[], M: ArrayLike<number>): number {
  const m = b.length;
  let s = 0;
  for (let i = 0; i < a.length; i++) for (let j = 0; j < m; j++) s += a[i]! * b[j]! * M[i * m + j]!;
  return s;
}

/** Row and column sums of a dense n × m plan. */
export function marginals(P: ArrayLike<number>, n: number, m: number): { rows: Float64Array; cols: Float64Array } {
  const rows = new Float64Array(n);
  const cols = new Float64Array(m);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      rows[i] += P[i * m + j]!;
      cols[j] += P[i * m + j]!;
    }
  return { rows, cols };
}

/** The plan matrix panel: n × m cells with row and column labels. */
export const MATRIX = { W: 260, H: 260, left: 28, top: 22, right: 4, bottom: 4 } as const;

/** Opacity of a plan cell: 0 for no mass, 0.75 for the mass `full` (a whole row of a permutation). */
export function planOpacity(p: number, full: number): number {
  return Math.min(0.75, Math.max(0, (0.75 * p) / full));
}

/** The cost plot: log ε across, cost up. */
export const PLOT = { W: 300, H: 260, left: 46, right: 12, top: 14, bottom: 36 } as const;
export const plotX = linear([Math.log10(EPSILONS[0]), 0], [PLOT.left + 10, PLOT.W - PLOT.right]);

/** The cost axis: from just below `lo` to just above `hi`, so both reference lines sit inside. */
export function costScale(lo: number, hi: number) {
  const pad = (hi - lo) * 0.08;
  return linear([lo - pad, hi + pad], [PLOT.H - PLOT.bottom, PLOT.top]);
}

/** The ε ticks of the cost plot. */
export const EPS_TICKS = [0.003, 0.01, 0.03, 0.1, 0.3, 1] as const;

/** A short label of an ε value: "0.003", "1". */
export function epsLabel(e: number): string {
  return String(Number(e.toPrecision(2)));
}
