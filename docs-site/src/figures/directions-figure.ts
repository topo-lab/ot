/**
 * Pure helpers of the Reproducible directions figure (DirectionsFigure.tsx): the controls' ranges, the reading
 * of `randomDirections`' row-major output, an orthographic view of the sphere for d = 3, and the plot's
 * geometry. No DOM, no colour.
 */
import { fixed } from "./plot.ts";

export type Dim = 2 | 3;
export const DIMS: readonly Dim[] = [2, 3];
export const COUNT = { min: 1, max: 128, default: 48 } as const;
export const SEED = { min: 0, max: 50, default: 7 } as const;
export const DEFAULT_DIM: Dim = 3;
/** Rows listed under the plot and marked in it. */
export const SHOWN_ROWS = 3;

/** The rows of a `count × d` row-major array. */
export function toRows(flat: ArrayLike<number>, d: number): number[][] {
  const out: number[][] = [];
  for (let k = 0; k + d <= flat.length; k += d) out.push(Array.from({ length: d }, (_, i) => flat[k + i]!));
  return out;
}

/** The largest | |u| − 1 | over the rows: how far from unit length the directions are. */
export function unitError(rows: readonly number[][]): number {
  let e = 0;
  for (const r of rows) e = Math.max(e, Math.abs(Math.hypot(...r) - 1));
  return e;
}

/** The elevation of the view above the equator, in radians. */
export const ELEVATION = 0.4;

/**
 * Orthographic view of a point of R³ from the direction (0, −cos a, sin a), a = ELEVATION: `x` across,
 * `y` up (z tilted toward the viewer), `depth` positive on the side facing the viewer.
 */
export function project(p: readonly number[]): { x: number; y: number; depth: number } {
  const s = Math.sin(ELEVATION);
  const c = Math.cos(ELEVATION);
  const [x, y, z] = [p[0]!, p[1]!, p[2] ?? 0];
  return { x, y: y * s + z * c, depth: -y * c + z * s };
}

/** The equator's image: an ellipse with half-axes 1 and sin(ELEVATION); its front half is y < 0 in the view. */
export const EQUATOR_RY = Math.sin(ELEVATION);

/** The plot: the unit disc in a 300 × 300 view box. */
export const PLOT = { W: 300, H: 300, r: 122 } as const;
export const cx = PLOT.W / 2;
export const cy = PLOT.H / 2;

/** View-box coordinates of a point of the unit disc (y up). */
export function toView(x: number, y: number): { x: number; y: number } {
  return { x: cx + x * PLOT.r, y: cy - y * PLOT.r };
}

/** A value as the table shows it: fixed decimals with a sign column (a space before positives). */
export function cell(v: number, digits = 6): string {
  return `${v < 0 || Object.is(v, -0) ? "−" : " "}${fixed(Math.abs(v), digits)}`;
}
