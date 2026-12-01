/**
 * Pure plotting helpers shared by the live figures: linear scales, ticks, number formatting and a seeded
 * generator for default data. No DOM, no colour (colours are theme variables in live-figure.css).
 */

/** A linear map from the interval [d0, d1] onto [r0, r1], with its inverse. */
export interface Scale {
  (v: number): number;
  invert(px: number): number;
  domain: readonly [number, number];
  range: readonly [number, number];
}

export function linear(domain: readonly [number, number], range: readonly [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const k = (r1 - r0) / (d1 - d0);
  const s = ((v: number) => r0 + (v - d0) * k) as Scale;
  s.invert = (px: number) => d0 + (px - r0) / k;
  s.domain = domain;
  s.range = range;
  return s;
}

/** `count + 1` evenly spaced values from `lo` to `hi`, both included. */
export function ticks(lo: number, hi: number, count: number): number[] {
  const out: number[] = [];
  for (let i = 0; i <= count; i++) out.push(lo + ((hi - lo) * i) / count);
  return out;
}

/** Fixed decimals; `∞` and `−∞` for the infinities, `NaN` as is. */
export function fixed(x: number, digits = 3): string {
  if (x === Infinity) return "∞";
  if (x === -Infinity) return "−∞";
  return x.toFixed(digits);
}

/** Clamp `v` into [lo, hi]. */
export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(Math.max(v, lo), hi);
}

/** Round to `digits` decimals (the precision a control or a drag sets). */
export function round(v: number, digits = 2): number {
  const k = 10 ** digits;
  return Math.round(v * k) / k;
}

/** mulberry32: a small seeded generator of uniform numbers in [0, 1), for reproducible default data. */
export function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A value of a log-scale slider: position `t` in [0, 1] mapped onto [lo, hi] geometrically. */
export function logValue(t: number, lo: number, hi: number): number {
  return lo * (hi / lo) ** t;
}

/** The inverse of `logValue`. */
export function logPosition(v: number, lo: number, hi: number): number {
  return Math.log(v / lo) / Math.log(hi / lo);
}

/** A value in scientific notation with a mantissa of `digits` decimals: 1.2e-7 → "1.20e-7". */
export function sci(x: number, digits = 2): string {
  if (!Number.isFinite(x)) return fixed(x);
  if (x === 0) return "0";
  return x.toExponential(digits).replace("e+", "e");
}
