/**
 * Pure helpers of the certificate figure (CertificateFigure.tsx): the problem (the Exact OT figure's clouds
 * with unequal weights), the 2-cycle the slider moves mass around, the certificate's quantities S, G and V as
 * the Certificates guide defines them, and the geometry of the figure's two panels. No DOM, no colour.
 */
import { INITIAL_X, INITIAL_Y, WEIGHTS } from "./exact-ot-figure.ts";
import { linear, logValue } from "./plot.ts";

/** The problem: five sources and five targets, unequal weights, the squared euclidean cost. */
export const PROBLEM = {
  X: INITIAL_X,
  Y: INITIAL_Y,
  a: WEIGHTS.unequal.a,
  b: WEIGHTS.unequal.b,
} as const;

/**
 * A 2-cycle of the plan: the entries (i, j) and (k, l) lose δ, the entries (i, l) and (k, j) gain it, so
 * every row and column sum stays the same. Indices from 0.
 */
export interface Cycle {
  i: number;
  j: number;
  k: number;
  l: number;
}

/** s1 → t5 and s3 → t2 lose δ; s1 → t2 and s3 → t5 gain it. Both losing entries are in emd's support. */
export const CYCLE: Cycle = { i: 0, j: 4, k: 2, l: 1 };

/** The tolerances offered to emdVerify. */
export const TOLS = [1e-9, 1e-6, 1e-3] as const;

/**
 * The δ slider: `steps + 1` positions, log-spaced from `lo` to `hi` (a tenth of a decade apart). `hi` stays
 * below the smaller losing mass (0.15), so no entry goes negative.
 */
export const DELTA = { lo: 1e-12, hi: 1e-1, steps: 110, initial: 40 } as const;

/** δ at a slider position. */
export function deltaAt(step: number): number {
  return logValue(step / DELTA.steps, DELTA.lo, DELTA.hi);
}

/** The four entries of the cycle, flat `i·m + j`, with the sign of the change. */
export function cycleEntries(c: Cycle, m: number): { index: number; sign: -1 | 1 }[] {
  return [
    { index: c.i * m + c.j, sign: -1 },
    { index: c.k * m + c.l, sign: -1 },
    { index: c.i * m + c.l, sign: 1 },
    { index: c.k * m + c.j, sign: 1 },
  ];
}

/** A copy of `plan` with δ moved around the cycle. */
export function perturb(plan: ArrayLike<number>, m: number, c: Cycle, delta: number): Float64Array {
  const out = Float64Array.from(plan);
  for (const e of cycleEntries(c, m)) out[e.index] = out[e.index]! + e.sign * delta;
  return out;
}

/** ⟨P, M⟩. */
export function planCost(plan: ArrayLike<number>, M: ArrayLike<number>): number {
  let s = 0;
  for (let t = 0; t < M.length; t++) s += plan[t]! * M[t]!;
  return s;
}

/** The reduced costs R_ij = M_ij − u_i − v_j. */
export function reducedCosts(M: ArrayLike<number>, u: ArrayLike<number>, v: ArrayLike<number>): Float64Array {
  const n = u.length;
  const m = v.length;
  const R = new Float64Array(n * m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) R[i * m + j] = M[i * m + j]! - u[i]! - v[j]!;
  return R;
}

/** The certificate's quantities, as the guide defines them (plain sums; the engine uses error-free ones). */
export interface Quantities {
  /** S = Σ P_ij |M_ij|, the cost the plan moves. */
  S: number;
  /** G = Σ P_ij |R_ij|, the complementary-slackness gap. */
  G: number;
  /** V = Σ min(r_i, c_j) · max(0, −R_ij − tol·|M_ij|), the dual infeasibility. */
  V: number;
  /** ⟨P, M⟩. */
  cost: number;
}

export function quantities(
  plan: ArrayLike<number>,
  M: ArrayLike<number>,
  u: ArrayLike<number>,
  v: ArrayLike<number>,
  tol: number,
): Quantities {
  const n = u.length;
  const m = v.length;
  const r = new Float64Array(n);
  const c = new Float64Array(m);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      r[i] += plan[i * m + j]!;
      c[j] += plan[i * m + j]!;
    }
  let S = 0;
  let G = 0;
  let V = 0;
  let cost = 0;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      const p = plan[i * m + j]!;
      const mc = M[i * m + j]!;
      const R = mc - u[i]! - v[j]!;
      S += p * Math.abs(mc);
      G += p * Math.abs(R);
      cost += p * mc;
      V += Math.min(r[i]!, c[j]!) * Math.max(0, -R - tol * Math.abs(mc));
    }
  return { S, G, V, cost };
}

/**
 * The δ at which G + V reaches tol·S along the cycle, for a plan of cost S₀ = ⟨P, M⟩ at δ = 0 (M ≥ 0) whose
 * cycle gains `rise` = R_il + R_kj per unit of δ: δ·rise = tol·(S₀ + δ·rise).
 */
export function crossing(tol: number, S0: number, rise: number): number {
  return (tol * S0) / (rise * (1 - tol));
}

/** The numbers of a failing reason "… slackness G + violations V > tol·S = B", or null. */
export function reasonNumbers(reason: string): { G: number; V: number; bound: number } | null {
  const m = /slackness (\S+) \+ violations (\S+) > tol·S = (\S+)$/.exec(reason);
  return m ? { G: Number(m[1]), V: Number(m[2]), bound: Number(m[3]) } : null;
}

/** The plot of G + V and tol·S against δ: log–log, decades from 1e-12 to 1e-1 and 1e-14 to 1. */
export const PLOT = { W: 300, H: 260, left: 46, right: 10, top: 12, bottom: 36, xLo: -12, xHi: -1, yLo: -14, yHi: 0 } as const;
export const plotX = linear([PLOT.xLo, PLOT.xHi], [PLOT.left, PLOT.W - PLOT.right]);
export const plotY = linear([PLOT.yLo, PLOT.yHi], [PLOT.H - PLOT.bottom, PLOT.top]);

/** The y position of a positive value on the log axis, clamped to the plot; 0 and below sit on the floor. */
export function logY(v: number): number {
  if (!(v > 0)) return plotY(PLOT.yLo);
  return plotY(Math.min(PLOT.yHi, Math.max(PLOT.yLo, Math.log10(v))));
}

/** "1e-9" for a decade exponent. */
export function decadeLabel(e: number): string {
  return e === 0 ? "1" : `1e${e}`;
}

/** The matrix panel: n × m cells with row and column labels. */
export const GRID = { W: 260, H: 260, left: 28, top: 22, right: 4, bottom: 4 } as const;

/** Opacity of a reduced-cost cell: 0.03 at R = 0, 0.4 at the largest R. */
export function reducedOpacity(R: number, max: number): number {
  if (!(max > 0)) return 0.03;
  return 0.03 + (0.37 * Math.max(0, R)) / max;
}
