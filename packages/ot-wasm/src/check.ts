/**
 * Argument checks shared by the API (internal). A value of the wrong type is
 * a `TypeError`, a value out of range a `RangeError`; both messages name the
 * parameter as the caller wrote it (`opts.maxIter`, `x.d`).
 */

/** Weights, matrices and values: a `Float64Array`, or an array of numbers (converted). */
export type Vec = Float64Array | number[];

/** A point cloud: `n` points of `d` coordinates, row-major (`coords[i·d + c]`). */
export interface PointCloud {
  /** The coordinates, point after point (length `n · d`). */
  coords: Float64Array;
  /** Coordinates per point (a positive integer). */
  d: number;
}

/** Largest value of an integer control: the wasm boundary takes u32. */
export const U32_MAX = 0xffffffff;

/** How a wrong value is described in a message. */
export function kind(v: unknown): string {
  if (v === null || v === undefined) return String(v);
  if (Array.isArray(v)) return "an array";
  if (ArrayBuffer.isView(v)) return `a ${v.constructor.name}`;
  return typeof v === "object" ? "an object" : `${typeof v} ${String(v)}`;
}

/** A `Float64Array` as it is, an array converted; anything else is a `TypeError`. */
export function f64(v: unknown, name: string): Float64Array {
  if (v instanceof Float64Array) return v;
  if (Array.isArray(v)) return Float64Array.from(v);
  throw new TypeError(`${name} must be a Float64Array or an array of numbers, got ${kind(v)}`);
}

/** A `Float64Array` or an array, unconverted (for callers that copy it into wasm memory themselves). */
export function vec(v: unknown, name: string): Vec {
  if (v instanceof Float64Array || Array.isArray(v)) return v;
  throw new TypeError(`${name} must be a Float64Array or an array of numbers, got ${kind(v)}`);
}

/** A number (any value; ranges are the engine's to check). */
export function num(v: unknown, name: string): number {
  if (typeof v !== "number") throw new TypeError(`${name} must be a number, got ${kind(v)}`);
  return v;
}

/** An integer control in `[min, 2³² − 1]`: the wasm boundary would truncate a fraction and wrap anything else. */
export function u32(v: unknown, name: string, min: number, max = U32_MAX): number {
  num(v, name);
  if (!Number.isSafeInteger(v) || (v as number) < min || (v as number) > max)
    throw new RangeError(`${name} must be an integer from ${min} to ${max}, got ${v}`);
  return v as number;
}

/** A boolean. */
export function bool(v: unknown, name: string): boolean {
  if (typeof v !== "boolean") throw new TypeError(`${name} must be a boolean, got ${kind(v)}`);
  return v;
}

/** One of `allowed`. */
export function oneOf<T extends string>(v: unknown, name: string, allowed: readonly T[]): T {
  if (typeof v !== "string") throw new TypeError(`${name} must be a string, got ${kind(v)}`);
  if (!allowed.includes(v as T)) throw new RangeError(`${name} must be ${allowed.map((a) => `"${a}"`).join(" or ")}, got "${v}"`);
  return v as T;
}

/** An options object (`undefined` reads as `{}`). */
export function options<T extends object>(v: unknown, name: string): Partial<T> {
  if (v === undefined) return {};
  if (v === null || typeof v !== "object" || Array.isArray(v)) throw new TypeError(`${name} must be an object, got ${kind(v)}`);
  return v as Partial<T>;
}

/** A point cloud with at least one point; returns its number of points. */
export function cloud(v: unknown, name: string): number {
  if (v === null || typeof v !== "object" || !((v as PointCloud).coords instanceof Float64Array))
    throw new TypeError(`${name} must be a point cloud { coords: Float64Array, d: number }, got ${kind(v)}`);
  const { coords, d } = v as PointCloud;
  u32(d, `${name}.d`, 1);
  if (coords.length === 0 || coords.length % d !== 0)
    throw new RangeError(`${name}.coords must hold a positive whole number of points of ${d} coordinates, got length ${coords.length}`);
  return coords.length / d;
}

/** `length` must be `expected`. */
export function sized(length: number, expected: number, name: string, what: string): void {
  if (length !== expected) throw new RangeError(`${name} must have ${what} (${expected}), got length ${length}`);
}
