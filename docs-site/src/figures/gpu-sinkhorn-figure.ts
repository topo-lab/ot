/**
 * Pure helpers of the WebGPU Sinkhorn figure (GpuSinkhornFigure.tsx): the default clouds, the ε slider, the
 * options both solvers get, the barycentric map read from a plan and the geometry of the panel. No DOM, no
 * colour, no package.
 */
import { linear, rng } from "./plot.ts";

export interface Pt {
  x: number;
  y: number;
}

/** Points per cloud. */
export const N = 256;

/** `n` points uniform in a disc of radius r around (cx, cy). */
export function disc(seed: number, n: number, cx: number, cy: number, r: number): Pt[] {
  const g = rng(seed);
  const out: Pt[] = [];
  while (out.length < n) {
    const u = 2 * g() - 1;
    const v = 2 * g() - 1;
    if (u * u + v * v <= 1) out.push({ x: cx + r * u, y: cy + r * v });
  }
  return out;
}

/** `n` points uniform in the ring r0 ≤ |p − c| ≤ r1 around (cx, cy). */
export function ring(seed: number, n: number, cx: number, cy: number, r0: number, r1: number): Pt[] {
  const g = rng(seed);
  const out: Pt[] = [];
  while (out.length < n) {
    const u = 2 * g() - 1;
    const v = 2 * g() - 1;
    const d = Math.hypot(u, v);
    if (d <= 1 && d >= r0 / r1) out.push({ x: cx + r1 * u, y: cy + r1 * v });
  }
  return out;
}

/** Sources: a disc on the left; targets: a ring on the right; both in the unit square. */
export const X: readonly Pt[] = disc(11, N, 0.3, 0.5, 0.16);
export const Y: readonly Pt[] = ring(12, N, 0.7, 0.5, 0.14, 0.22);

/** Uniform weights 1/N. */
export const WEIGHTS: readonly number[] = Array.from({ length: N }, () => 1 / N);

/** Rows for `pointCloud`. */
export function rows(points: readonly Pt[]): number[][] {
  return points.map((p) => [p.x, p.y]);
}

/** The ε slider: 20 geometric steps per decade, from 0.001 (step 0) to 0.5 (step 54); default 0.01 (step 20). */
export const EPS = { perDecade: 20, steps: 54 } as const;
export function epsAt(step: number): number {
  return Number((10 ** (-3 + step / EPS.perDecade)).toPrecision(2));
}
export const DEFAULT_STEP = 20;

/** The options both solvers get: the same ε, tolerance and sweep budget. */
export function solveOptions(reg: number): { reg: number; tol: number; maxIter: number } {
  return { reg, tol: 1e-4, maxIter: 1000 };
}

/**
 * The barycentric map of a plan P (n × m, row-major): T(x_i) = Σ_j P_ij y_j / Σ_j P_ij, the mean of the
 * targets weighted by row i of the plan. A row of zero mass maps to NaN.
 */
export function barycentricMap(P: ArrayLike<number>, n: number, m: number, Y: readonly Pt[]): Pt[] {
  const out: Pt[] = [];
  for (let i = 0; i < n; i++) {
    let s = 0;
    let sx = 0;
    let sy = 0;
    for (let j = 0; j < m; j++) {
      const p = P[i * m + j]!;
      s += p;
      sx += p * Y[j]!.x;
      sy += p * Y[j]!.y;
    }
    out.push({ x: sx / s, y: sy / s });
  }
  return out;
}

/** Total mass and ⟨P, M⟩ of a plan. */
export function planTotals(P: ArrayLike<number>, M: ArrayLike<number>): { mass: number; cost: number } {
  let mass = 0;
  let cost = 0;
  for (let k = 0; k < P.length; k++) {
    mass += P[k]!;
    cost += P[k]! * M[k]!;
  }
  return { mass, cost };
}

/** Root mean square distance of points from their centroid. */
export function spread(points: readonly Pt[]): number {
  const cx = points.reduce((s, p) => s + p.x, 0) / points.length;
  const cy = points.reduce((s, p) => s + p.y, 0) / points.length;
  return Math.sqrt(points.reduce((s, p) => s + (p.x - cx) ** 2 + (p.y - cy) ** 2, 0) / points.length);
}

/** The plane: x in [0.1, 0.95], y in [0.25, 0.75], equal units, in a 400 × 245 view box. */
export const PLANE = { W: 400, H: 245, pad: 12 } as const;
export const px = linear([0.1, 0.95], [PLANE.pad, PLANE.W - PLANE.pad]);
export const py = linear([0.25, 0.75], [PLANE.H - PLANE.pad, PLANE.pad]);

/** Which solver produced the numbers: GpuSinkhorn, or the CPU fallback and why. */
export type Solver = "webgpu" | "cpu-no-gpu" | "cpu-no-adapter";

/** The solver for a browser: no `navigator.gpu`, a `GpuSinkhorn.create()` that rejected, or WebGPU. */
export function pickSolver(hasGpu: boolean, created: boolean): Solver {
  if (!hasGpu) return "cpu-no-gpu";
  return created ? "webgpu" : "cpu-no-adapter";
}
