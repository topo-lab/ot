/**
 * Pure helpers of the Persistence-diagram distances figure (DiagramDistancesFigure.tsx), after the tda docs'
 * figure: the two default diagrams, coordinate clamping, and the reading of the package's `[i0, j0, …]`
 * matchings into drawable segments. No DOM, no colour.
 */
import { fixed } from "./plot.ts";

/** Coordinate bounds of the diagram square `[DOMAIN_MIN, DOMAIN_MAX]²`. */
export const DOMAIN_MIN = 0;
export const DOMAIN_MAX = 4;

/** SVG geometry and axis ticks shared by both diagram panels. */
export const W = 360;
export const H = 300;
export const PAD = { l: 38, r: 16, t: 18, b: 38 } as const;
export const TICKS = [0, 1, 2, 3, 4] as const;
export const HIT_RADIUS_SVG = 22;

/** Map a birth coordinate in `[DOMAIN_MIN, DOMAIN_MAX]` to SVG x. */
export function sx(v: number): number {
  return PAD.l + ((v - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * (W - PAD.l - PAD.r);
}

/** Map a death coordinate in `[DOMAIN_MIN, DOMAIN_MAX]` to SVG y (y-down). */
export function sy(v: number): number {
  return H - PAD.b - ((v - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * (H - PAD.t - PAD.b);
}

/** Inverse of `sx`: map SVG x back to birth coordinate. */
export function invX(px: number): number {
  return DOMAIN_MIN + ((px - PAD.l) / (W - PAD.l - PAD.r)) * (DOMAIN_MAX - DOMAIN_MIN);
}

/** Inverse of `sy`: map SVG y back to death coordinate. */
export function invY(py: number): number {
  return DOMAIN_MIN + ((H - PAD.b - py) / (H - PAD.t - PAD.b)) * (DOMAIN_MAX - DOMAIN_MIN);
}

/** Closed SVG path for a diamond marker centred at `(cx, cy)` with half-diagonal `r`. */
export function diamondPath(cx: number, cy: number, r: number): string {
  return `M${cx.toFixed(1)},${(cy - r).toFixed(1)}L${(cx + r).toFixed(1)},${cy.toFixed(1)}L${cx.toFixed(1)},${(cy + r).toFixed(1)}L${(cx - r).toFixed(1)},${cy.toFixed(1)}Z`;
}

/** Selectable Wasserstein orders `q` (all finite and ≥ 1). */
export const WASSERSTEIN_ORDERS = [1, 2, 4] as const;
export type WassersteinOrder = (typeof WASSERSTEIN_ORDERS)[number];

/** One finite point `(birth, death)` of a persistence diagram, with `birth <= death`. */
export interface DiagramPoint {
  birth: number;
  death: number;
}

/** Identifies one point across the two diagrams `D` and `E`. */
export interface PointRef {
  side: "D" | "E";
  index: number;
}

/**
 * Default diagrams `D` and `E` (3 points each).
 * Chosen so that under the default `L∞` ground metric:
 * - `diagramBottleneck` pairs D1↔E1 (0.8), D2→diag (0.85, unique attaining segment), D3↔E2 (0.3), E3→diag (0.3), giving distance `0.85`;
 * - `diagramWasserstein(..., { order: 1 })` chooses a different matching: D1→diag (1.3), D2↔E1 (0.3), D3↔E2 (0.3), E3→diag (0.3), giving distance `2.2`;
 * - raising `order` to `2` or `4` switches the Wasserstein matching back to the bottleneck matching as `W_q` decreases toward `d_B`.
 */
export const INITIAL_D: readonly DiagramPoint[] = [
  { birth: 0.3, death: 2.9 },
  { birth: 0.8, death: 2.5 },
  { birth: 1.7, death: 3.7 },
];

export const INITIAL_E: readonly DiagramPoint[] = [
  { birth: 1.1, death: 2.8 },
  { birth: 2.0, death: 3.9 },
  { birth: 2.8, death: 3.4 },
];

/** Copy a point list into fresh mutable objects. */
export function clonePoints(points: readonly DiagramPoint[]): DiagramPoint[] {
  return points.map((p) => ({ birth: p.birth, death: p.death }));
}

/** Flatten `[{ birth, death }, …]` into `[birth0, death0, …]` as accepted by `diagramBottleneck` and `diagramWasserstein`. */
export function flattenDiagram(points: readonly DiagramPoint[]): number[] {
  const out: number[] = [];
  for (const p of points) out.push(p.birth, p.death);
  return out;
}

/** Round to two decimals and clamp into the upper triangle `DOMAIN_MIN <= birth <= death <= DOMAIN_MAX`. */
export function clampPoint(birth: number, death: number): DiagramPoint {
  const b = Math.round(Math.min(Math.max(birth, DOMAIN_MIN), DOMAIN_MAX) * 100) / 100;
  const d = Math.round(Math.min(Math.max(death, b), DOMAIN_MAX) * 100) / 100;
  return { birth: b, death: d };
}

/** Nearest point on the diagonal `y = x` to `(birth, death)` (optimal for every `L_p` with `p >= 1`). */
export function diagonalProjection(p: DiagramPoint): DiagramPoint {
  const mid = (p.birth + p.death) / 2;
  return { birth: mid, death: mid };
}

/** One segment of a matching returned by `diagramBottleneck` or `diagramWasserstein`. */
export interface MatchedSegment {
  /** Index into `D`, or `-1` when an `E` point is matched to the diagonal. */
  dIndex: number;
  /** Index into `E`, or `-1` when a `D` point is matched to the diagonal. */
  eIndex: number;
  from: DiagramPoint;
  to: DiagramPoint;
  toDiagonal: boolean;
  /** `L∞` length of this segment (equals the ground-metric cost when `internalP = Infinity`). */
  linfCost: number;
}

/** Convert a flat `[i0, j0, …]` matching returned by the package into drawable segments. */
export function matchingSegments(
  D: readonly DiagramPoint[],
  E: readonly DiagramPoint[],
  matching: ArrayLike<number>,
): MatchedSegment[] {
  const segments: MatchedSegment[] = [];
  for (let k = 0; k + 1 < matching.length; k += 2) {
    const i = matching[k]!;
    const j = matching[k + 1]!;
    if (i >= 0 && j >= 0) {
      const a = D[i]!;
      const b = E[j]!;
      segments.push({
        dIndex: i,
        eIndex: j,
        from: a,
        to: b,
        toDiagonal: false,
        linfCost: Math.max(Math.abs(a.birth - b.birth), Math.abs(a.death - b.death)),
      });
    } else if (i >= 0 && j === -1) {
      const a = D[i]!;
      const proj = diagonalProjection(a);
      segments.push({
        dIndex: i,
        eIndex: -1,
        from: a,
        to: proj,
        toDiagonal: true,
        linfCost: (a.death - a.birth) / 2,
      });
    } else if (i === -1 && j >= 0) {
      const b = E[j]!;
      const proj = diagonalProjection(b);
      segments.push({
        dIndex: -1,
        eIndex: j,
        from: b,
        to: proj,
        toDiagonal: true,
        linfCost: (b.death - b.birth) / 2,
      });
    }
  }
  return segments;
}

/** Fixed decimals (3 by default), `∞` for Infinity. */
export const formatFixed = fixed;

/** Point label `D1`, `D2`, … or `E1`, `E2`, … (1-based for readers). */
export function pointLabel(ref: PointRef): string {
  return `${ref.side}${ref.index + 1}`;
}

/** Find the diagram point closest to SVG coordinates `(x, y)` within `HIT_RADIUS_SVG`, or `null`. */
export function findNearestPoint(
  D: readonly DiagramPoint[],
  E: readonly DiagramPoint[],
  x: number,
  y: number,
): PointRef | null {
  let best: PointRef | null = null;
  let bestDist = HIT_RADIUS_SVG;
  D.forEach((p, index) => {
    const dist = Math.hypot(sx(p.birth) - x, sy(p.death) - y);
    if (dist <= bestDist) {
      bestDist = dist;
      best = { side: "D", index };
    }
  });
  E.forEach((p, index) => {
    const dist = Math.hypot(sx(p.birth) - x, sy(p.death) - y);
    if (dist <= bestDist) {
      bestDist = dist;
      best = { side: "E", index };
    }
  });
  return best;
}

/** Whether a matching segment attains the positive bottleneck distance `attainingDistance`. */
export function isAttainingSegment(seg: MatchedSegment, attainingDistance: number | null): boolean {
  return attainingDistance !== null && attainingDistance > 0 && Math.abs(seg.linfCost - attainingDistance) <= 1e-6;
}
