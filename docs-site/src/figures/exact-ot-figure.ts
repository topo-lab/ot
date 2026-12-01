/**
 * Pure helpers of the Exact OT figure (ExactOtFigure.tsx): the default clouds and weights, the metrics the
 * figure offers to `pairwiseCost`, the geometry of its two panels and the reading of an `emd` result into
 * drawable flows. No DOM, no colour.
 */
import { clamp, linear, round } from "./plot.ts";

export interface Pt {
  x: number;
  y: number;
}

/**
 * Five sources and five targets in the unit square, placed so that each of the three metrics gives a
 * different optimal plan with uniform weights.
 */
export const INITIAL_X: readonly Pt[] = [
  { x: 0.42, y: 0.6 },
  { x: 0.26, y: 0.5 },
  { x: 0.07, y: 0.35 },
  { x: 0.37, y: 0.25 },
  { x: 0.14, y: 0.62 },
];
export const INITIAL_Y: readonly Pt[] = [
  { x: 0.85, y: 0.9 },
  { x: 0.68, y: 0.41 },
  { x: 0.79, y: 0.51 },
  { x: 0.74, y: 0.73 },
  { x: 0.9, y: 0.63 },
];

export type WeightsId = "uniform" | "unequal";

/** Uniform weights (solved as an assignment, 0 pivots) or unequal ones (network simplex). Each sums to 1. */
export const WEIGHTS: Record<WeightsId, { a: readonly number[]; b: readonly number[] }> = {
  uniform: { a: [0.2, 0.2, 0.2, 0.2, 0.2], b: [0.2, 0.2, 0.2, 0.2, 0.2] },
  unequal: { a: [0.3, 0.1, 0.25, 0.15, 0.2], b: [0.1, 0.25, 0.3, 0.2, 0.15] },
};

export type MetricId = "sqeuclidean" | "euclidean" | "cityblock";

/** The ground costs offered, as `pairwiseCost` options. */
export const METRICS: readonly { id: MetricId; label: string; options: { metric: string; p?: number } }[] = [
  { id: "sqeuclidean", label: "sqeuclidean", options: { metric: "sqeuclidean" } },
  { id: "euclidean", label: "euclidean", options: { metric: "euclidean" } },
  { id: "cityblock", label: "minkowski, p = 1", options: { metric: "minkowski", p: 1 } },
];

export function metricOptions(id: MetricId): { metric: "sqeuclidean" | "euclidean" | "minkowski"; p?: number } {
  return METRICS.find((m) => m.id === id)!.options as { metric: "sqeuclidean" | "euclidean" | "minkowski"; p?: number };
}

export function clonePoints(points: readonly Pt[]): Pt[] {
  return points.map((p) => ({ x: p.x, y: p.y }));
}

/** Rows for `pointCloud`. */
export function rows(points: readonly Pt[]): number[][] {
  return points.map((p) => [p.x, p.y]);
}

/** A dragged point, rounded to 0.01 and kept in the unit square. */
export function clampPt(x: number, y: number): Pt {
  return { x: round(clamp(x, 0, 1)), y: round(clamp(y, 0, 1)) };
}

/** The plane panel: the unit square in a 300 × 300 view box. */
export const PLANE = { W: 300, H: 300, pad: 14 } as const;
export const px = linear([0, 1], [PLANE.pad, PLANE.W - PLANE.pad]);
export const py = linear([0, 1], [PLANE.H - PLANE.pad, PLANE.pad]);

/** The matrix panel: n × m cells with row and column labels. */
export const MATRIX = { W: 300, H: 300, left: 30, top: 24, right: 6, bottom: 6 } as const;

export function cellSize(n: number, m: number): { w: number; h: number } {
  return {
    w: (MATRIX.W - MATRIX.left - MATRIX.right) / m,
    h: (MATRIX.H - MATRIX.top - MATRIX.bottom) / n,
  };
}

/** Radius of a point of weight `w`: the area is proportional to the weight, 7 px at the uniform weight. */
export function weightRadius(w: number, total: number, count: number): number {
  return 7 * Math.sqrt((w * count) / total);
}

/** One positive entry of the plan, `mass` moved from source `i` to target `j`. */
export interface Flow {
  i: number;
  j: number;
  mass: number;
}

/** The plan's support entries, from `emd`'s `support` (flat `i·m + j`) and `mass`. */
export function flows(support: ArrayLike<number>, mass: ArrayLike<number>, m: number): Flow[] {
  const out: Flow[] = [];
  for (let t = 0; t < support.length; t++) {
    const k = support[t]!;
    out.push({ i: Math.floor(k / m), j: k % m, mass: mass[t]! });
  }
  return out;
}

/** Stroke width of a flow: proportional to its mass, 3 px at the uniform weight 1/n. */
export function flowWidth(mass: number, total: number, count: number): number {
  return (3 * mass * count) / total;
}

/** Whether a flow is drawn: its line would be at least 0.2 px wide (a support entry can carry 4e-16). */
export function visibleFlow(mass: number, total: number, count: number): boolean {
  return flowWidth(mass, total, count) >= 0.2;
}

/** Opacity of a cost cell: 0.04 for the smallest entry of `M`, 0.4 for the largest. */
export function cellOpacity(cost: number, min: number, max: number): number {
  if (!(max > min)) return 0.04;
  return 0.04 + (0.36 * (cost - min)) / (max - min);
}

/** The point of either cloud nearest to (x, y) in view-box units, within `radius`; null if none. */
export function nearest(
  X: readonly Pt[],
  Y: readonly Pt[],
  x: number,
  y: number,
  radius = 20,
): { side: "x" | "y"; index: number } | null {
  let best: { side: "x" | "y"; index: number } | null = null;
  let bestD = radius;
  for (const [side, pts] of [
    ["x", X],
    ["y", Y],
  ] as const) {
    pts.forEach((p, index) => {
      const d = Math.hypot(px(p.x) - x, py(p.y) - y);
      if (d <= bestD) {
        bestD = d;
        best = { side, index };
      }
    });
  }
  return best;
}
