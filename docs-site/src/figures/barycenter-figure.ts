/**
 * Pure helpers of the Barycenters figure (BarycenterFigure.tsx): the support on [0, 1], the two input
 * histograms, the solver settings, the exact (unregularised) W₂ barycenter of two histograms on the line from
 * their quantile functions, moments, and the geometry of the plot. No DOM, no colour.
 */
import { linear, type Scale } from "./plot.ts";

/** Number of support points, evenly spaced on [0, 1]. */
export const N = 48;

/** The support x_i = i / (N − 1). */
export const SUPPORT: readonly number[] = Array.from({ length: N }, (_, i) => i / (N - 1));

/** A discretised Gaussian bump on the support, normalised to mass 1. */
export function bump(centre: number, width: number, xs: readonly number[] = SUPPORT): number[] {
  const h = xs.map((x) => Math.exp(-0.5 * ((x - centre) / width) ** 2));
  const s = h.reduce((a, v) => a + v, 0);
  return h.map((v) => v / s);
}

/** The two inputs: a narrow bump on the left (b₁) and a wider one on the right (b₂), each of mass 1. */
export const B1: readonly number[] = bump(0.22, 0.04);
export const B2: readonly number[] = bump(0.72, 0.08);

/** The regularisations offered, as buttons. */
export const REGS = [0.002, 0.005, 0.01, 0.02] as const;
export type Reg = (typeof REGS)[number];
export const DEFAULT_REG: Reg = 0.01;
export const DEFAULT_LAMBDA = 0.5;
/** Tolerance and iteration budget: every setting converges well inside the budget at this tolerance. */
export const TOL = 1e-5;
export const MAX_ITER = 1000;

/** `hists` for `barycenter`: b₁ then b₂, row-major 2 × N. */
export function histograms(): Float64Array {
  return new Float64Array([...B1, ...B2]);
}

/** Weights [1 − λ, λ]. */
export function weights(lambda: number): [number, number] {
  return [1 - lambda, lambda];
}

/** Rows for `pointCloud`: the support as N one-dimensional points. */
export function supportRows(xs: readonly number[] = SUPPORT): number[][] {
  return xs.map((x) => [x]);
}

/** Mean and standard deviation of a histogram `h` on the points `xs`. */
export function moments(xs: readonly number[], h: ArrayLike<number>): { mass: number; mean: number; sd: number } {
  let mass = 0;
  let m1 = 0;
  for (let i = 0; i < xs.length; i++) {
    mass += h[i]!;
    m1 += h[i]! * xs[i]!;
  }
  const mean = m1 / mass;
  let v = 0;
  for (let i = 0; i < xs.length; i++) v += h[i]! * (xs[i]! - mean) ** 2;
  return { mass, mean, sd: Math.sqrt(v / mass) };
}

/**
 * Standard deviation of a histogram on an even grid read as a step density (each point's mass spread evenly
 * over its cell): the point variance plus Δ²/12. The figure's sd, for the barycenter and the exact one alike.
 */
export function stepSd(xs: readonly number[], h: ArrayLike<number>): number {
  const dx = xs[1]! - xs[0]!;
  return Math.sqrt(moments(xs, h).sd ** 2 + dx ** 2 / 12);
}

/** One piece of the exact barycenter: mass `m` spread evenly over [z0, z1]. */
export interface Piece {
  z0: number;
  z1: number;
  m: number;
}

/**
 * The exact W₂ barycenter of two histograms on an even grid `xs`, each read as a step density (the mass of a
 * point spread evenly over its grid cell), with weights [1 − λ, λ]. On the line its quantile function is
 * (1 − λ)·Q₁ + λ·Q₂; both are piecewise linear, so the barycenter is a sum of pieces of even density between
 * the knots of the two cumulative distributions. Returns the pieces and the barycenter's mean and standard
 * deviation, computed from them exactly.
 */
export function exactBarycenter(
  xs: readonly number[],
  h1: ArrayLike<number>,
  h2: ArrayLike<number>,
  lambda: number,
): { pieces: Piece[]; mean: number; sd: number } {
  const n = xs.length;
  const dx = xs[1]! - xs[0]!;
  const cum = (h: ArrayLike<number>) => {
    const c = [0];
    for (let i = 0; i < n; i++) c.push(c[i]! + h[i]!);
    return c;
  };
  const c1 = cum(h1);
  const c2 = cum(h2);
  const end = Math.min(c1[n]!, c2[n]!);
  // Q(t) inside cell i of a histogram with cumulative sums c.
  const q = (h: ArrayLike<number>, c: number[], i: number, t: number) => xs[i]! - dx / 2 + (dx * (t - c[i]!)) / h[i]!;
  const pieces: Piece[] = [];
  let i = 0;
  let j = 0;
  let t = 0;
  while (i < n && j < n && t < end) {
    if (c1[i + 1]! <= t) {
      i++;
      continue;
    }
    if (c2[j + 1]! <= t) {
      j++;
      continue;
    }
    const t1 = Math.min(c1[i + 1]!, c2[j + 1]!, end);
    const z0 = (1 - lambda) * q(h1, c1, i, t) + lambda * q(h2, c2, j, t);
    const z1 = (1 - lambda) * q(h1, c1, i, t1) + lambda * q(h2, c2, j, t1);
    pieces.push({ z0, z1, m: t1 - t });
    t = t1;
  }
  let mass = 0;
  let m1 = 0;
  let m2 = 0;
  for (const p of pieces) {
    mass += p.m;
    m1 += (p.m * (p.z0 + p.z1)) / 2;
    m2 += (p.m * (p.z0 * p.z0 + p.z0 * p.z1 + p.z1 * p.z1)) / 3;
  }
  const mean = m1 / mass;
  return { pieces, mean, sd: Math.sqrt(Math.max(m2 / mass - mean * mean, 0)) };
}

/** The mass of the pieces in each grid cell [x_i − Δ/2, x_i + Δ/2]: the drawable form of `exactBarycenter`. */
export function onGrid(xs: readonly number[], pieces: readonly Piece[]): number[] {
  const dx = xs[1]! - xs[0]!;
  const out = new Array<number>(xs.length).fill(0);
  for (const { z0, z1, m } of pieces) {
    const w = z1 - z0;
    const first = Math.max(0, Math.floor((z0 - xs[0]! + dx / 2) / dx));
    const last = Math.min(xs.length - 1, Math.floor((z1 - xs[0]! + dx / 2) / dx));
    for (let k = first; k <= last; k++) {
      const lo = Math.max(z0, xs[k]! - dx / 2);
      const hi = Math.min(z1, xs[k]! + dx / 2);
      out[k]! += w > 0 ? (m * Math.max(hi - lo, 0)) / w : k === first ? m : 0;
    }
  }
  return out;
}

/**
 * The plot: x in [0, 1] across a view box `w` wide (the plot's width in CSS pixels, so text keeps its size),
 * mass per support point up to Y_MAX.
 */
export const PLOT = { H: 200, l: 10, r: 12, t: 12, b: 26 } as const;
export const Y_MAX = 0.22;

export interface PlotScales {
  w: number;
  bx: Scale;
  by: Scale;
}

export function plotScales(w: number): PlotScales {
  return { w, bx: linear([0, 1], [PLOT.l, w - PLOT.r]), by: linear([0, Y_MAX], [PLOT.H - PLOT.b, PLOT.t]) };
}

/** An SVG polyline path through (xs[i], h[i]); values above Y_MAX are drawn at Y_MAX. */
export function curvePath(s: PlotScales, xs: readonly number[], h: ArrayLike<number>): string {
  let d = "";
  for (let i = 0; i < xs.length; i++) {
    d += `${i === 0 ? "M" : "L"}${s.bx(xs[i]!).toFixed(1)},${s.by(Math.min(h[i]!, Y_MAX)).toFixed(1)}`;
  }
  return d;
}

/** The same curve closed down to the axis, for a filled area. */
export function areaPath(s: PlotScales, xs: readonly number[], h: ArrayLike<number>): string {
  const base = s.by(0).toFixed(1);
  return `${curvePath(s, xs, h)}L${s.bx(xs[xs.length - 1]!).toFixed(1)},${base}L${s.bx(xs[0]!).toFixed(1)},${base}Z`;
}
