/**
 * Pure helpers of the Sinkhorn divergence figure (SinkhornDivergenceFigure.tsx): the cloud α, its copy β
 * shifted by t along x, the shifts of the slider and the sweep, the ε values offered, and the geometry of
 * the plane and the plot. No DOM, no colour.
 */
import { linear } from "./plot.ts";

export interface Pt {
  x: number;
  y: number;
}

/** α: six points with uniform weights. */
export const CLOUD: readonly Pt[] = [
  { x: 0.43, y: 0.58 },
  { x: 0.55, y: 0.66 },
  { x: 0.49, y: 0.42 },
  { x: 0.63, y: 0.5 },
  { x: 0.37, y: 0.47 },
  { x: 0.58, y: 0.37 },
];

export const WEIGHTS: readonly number[] = CLOUD.map(() => 1 / CLOUD.length);

/** The shifts: 41 values from −0.4 to 0.4, 0.02 apart; the slider's positions and the sweep's points. */
export const SHIFTS: readonly number[] = Array.from({ length: 41 }, (_, k) => Math.round((-0.4 + 0.02 * k) * 100) / 100);
export const INITIAL_SHIFT_INDEX = 30; // t = 0.2

/** The ε (reg) values offered, and the default. */
export const EPSILONS = [0.01, 0.03, 0.1] as const;
export const INITIAL_EPS = 0.03;

/** β: α shifted by t along x. */
export function shifted(points: readonly Pt[], t: number): Pt[] {
  return points.map((p) => ({ x: p.x + t, y: p.y }));
}

/** Rows for `pointCloud`. */
export function rows(points: readonly Pt[]): number[][] {
  return points.map((p) => [p.x, p.y]);
}

/** The plane: x from −0.1 to 1.1, y from 0.2 to 0.8, in a 300 × 150 view box. */
export const PLANE = { W: 300, H: 150, pad: 8 } as const;
export const px = linear([-0.1, 1.1], [PLANE.pad, PLANE.W - PLANE.pad]);
export const py = linear([0.2, 0.8], [PLANE.H - PLANE.pad, PLANE.pad]);

/** The plot: t across, value up from 0 to 0.2. */
export const PLOT = { W: 300, H: 220, left: 40, right: 10, top: 12, bottom: 34, yHi: 0.2 } as const;
export const plotX = linear([-0.4, 0.4], [PLOT.left, PLOT.W - PLOT.right]);
export const plotY = linear([0, PLOT.yHi], [PLOT.H - PLOT.bottom, PLOT.top]);
export const T_TICKS = [-0.4, -0.2, 0, 0.2, 0.4] as const;
export const V_TICKS = [0, 0.05, 0.1, 0.15, 0.2] as const;

/** A signed shift as the slider shows it: "+0.20", "−0.10", "0.00". */
export function shiftLabel(t: number): string {
  if (t === 0) return "0.00";
  return `${t > 0 ? "+" : "−"}${Math.abs(t).toFixed(2)}`;
}
