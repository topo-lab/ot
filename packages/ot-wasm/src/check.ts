/**
 * Argument checks shared by the API (internal). A value of the wrong type is
 * a `TypeError`, a value out of range a `RangeError`; both messages name the
 * parameter as the caller wrote it (`opts.maxIter`, `x.d`).
 */

/** Weights, matrices and values: a `Float64Array`, or an array of numbers (converted). */
export type Vec = Float64Array | number[];

/** A point cloud: `n` points of `d` coordinates, row-major (`coords[i·d + c]`); no other keys. */
export interface PointCloud {
  /** The coordinates, point after point (length `n · d`). */
  coords: Float64Array;
  /** Coordinates per point (a positive integer). */
  d: number;
}

/** Largest value of an integer control: the wasm boundary takes u32. */
export const U32_MAX = 0xffffffff;

/** `%TypedArray%.prototype[Symbol.toStringTag]`: a typed array's own name, from any realm; `undefined` for anything else. */
const typedArrayTag = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Uint8Array.prototype), Symbol.toStringTag)!.get!;

/**
 * The kind of a typed array (`"Float64Array"`, …) whatever realm made it (a
 * Node `vm` context, an iframe, a test runner's sandbox), where `instanceof`
 * sees only this realm's; `undefined` for anything that is not a typed array
 * (a `DataView` included).
 */
export function typedName(v: unknown): string | undefined {
  return typedArrayTag.call(v) as string | undefined;
}

/** How a wrong value is described in a message. */
export function kind(v: unknown): string {
  if (v === null || v === undefined) return String(v);
  if (Array.isArray(v)) return "an array";
  if (ArrayBuffer.isView(v)) return `a ${typedName(v) ?? "DataView"}`;
  return typeof v === "object" ? "an object" : `${typeof v} ${String(v)}`;
}

/** A `TypeError` unless every entry of the array `v` is a number (a string, `null`, a boolean or a hole is not). */
function numbers(v: readonly unknown[], name: string): void {
  for (let i = 0; i < v.length; i++) {
    if (typeof v[i] !== "number") throw new TypeError(`${name}[${i}] must be a number, got ${i in v ? kind(v[i]) : "a hole"}`);
  }
}

/** A `Float64Array` as it is, an array of numbers converted; anything else is a `TypeError`. */
export function f64(v: unknown, name: string): Float64Array {
  if (typedName(v) === "Float64Array") return v as Float64Array;
  if (Array.isArray(v)) {
    numbers(v, name);
    return Float64Array.from(v as number[]);
  }
  throw new TypeError(`${name} must be a Float64Array or an array of numbers, got ${kind(v)}`);
}

/** A `Float64Array` or an array of numbers, unconverted (for callers that copy it into wasm memory themselves). */
export function vec(v: unknown, name: string): Vec {
  if (typedName(v) === "Float64Array") return v as Float64Array;
  if (Array.isArray(v)) {
    numbers(v, name);
    return v as number[];
  }
  throw new TypeError(`${name} must be a Float64Array or an array of numbers, got ${kind(v)}`);
}

/**
 * The entries of an array-like of numbers as a `Float32Array` (a
 * `Float32Array` as it is); an entry that is not a number is a `TypeError`.
 */
export function f32(v: unknown, name: string): Float32Array {
  const t = typedName(v);
  if (t === "Float32Array") return v as Float32Array;
  if (t !== undefined && !t.startsWith("Big")) return Float32Array.from(v as ArrayLike<number>);
  if (v === null || typeof v !== "object" || typeof (v as ArrayLike<unknown>).length !== "number" || ArrayBuffer.isView(v))
    throw new TypeError(`${name} must be an array of numbers or a typed array, got ${kind(v)}`);
  const a = v as ArrayLike<unknown>;
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    if (typeof x !== "number") throw new TypeError(`${name}[${i}] must be a number, got ${i in (a as object) ? kind(x) : "a hole"}`);
    out[i] = x;
  }
  return out;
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

/**
 * A `TypeError` `${fn}: unknown ${what} "${k}"${where}` for the first own key
 * `k` of the object `v` that is not one of `keys`, ending with the known key
 * it differs from only in case, if one does (`(did you mean "maxIter"?)`).
 */
function unknownKey(v: object, keys: readonly string[], fn: string, what: string, where: string): void {
  for (const k of Object.keys(v)) {
    if (keys.includes(k)) continue;
    const near = keys.find((q) => q.toLowerCase() === k.toLowerCase());
    throw new TypeError(`${fn}: unknown ${what} "${k}"${where}${near === undefined ? "" : ` (did you mean "${near}"?)`}`);
  }
}

/**
 * An options object (`undefined` reads as `{}`) of the function `fn`, whose
 * option keys are `keys`: another own key is a `TypeError` that names it,
 * with the known key it differs from only in case, if one does. A known
 * key set to `undefined` reads as absent.
 */
export function options<T extends object>(v: unknown, name: string, fn: string, keys: readonly (keyof T & string)[]): Partial<T> {
  if (v === undefined) return {};
  if (v === null || typeof v !== "object" || Array.isArray(v)) throw new TypeError(`${name} must be an object, got ${kind(v)}`);
  unknownKey(v, keys, fn, "option", "");
  return v as Partial<T>;
}

/**
 * An input object `name` of the function `fn` (a point cloud, a problem, a
 * result to check) may hold only `keys`: another own key is a `TypeError`
 * that names the function, the object and the key, as for options.
 */
export function known(v: object, name: string, fn: string, keys: readonly string[]): void {
  unknownKey(v, keys, fn, "key", ` in ${name}`);
}

/** The keys of a point cloud. */
const CLOUD_KEYS = ["coords", "d"] as const;

/** A point cloud `name` of the function `fn` with at least one point; returns its number of points. */
export function cloud(v: unknown, name: string, fn: string): number {
  if (v === null || typeof v !== "object" || typedName((v as PointCloud).coords) !== "Float64Array")
    throw new TypeError(`${name} must be a point cloud { coords: Float64Array, d: number }, got ${kind(v)}`);
  known(v, name, fn, CLOUD_KEYS);
  const { coords, d } = v as PointCloud;
  u32(d, `${name}.d`, 1);
  if (coords.length === 0 || coords.length % d !== 0)
    throw new RangeError(`${name}.coords must hold a positive whole number of points of ${d} coordinates, got length ${coords.length}`);
  return coords.length / d;
}

/** A `RangeError` naming the first entry of `v` that is not finite (`name[i]`). */
export function finite(v: ArrayLike<number>, name: string): void {
  for (let i = 0; i < v.length; i++) if (!Number.isFinite(v[i])) throw new RangeError(`${name}[${i}] must be finite, got ${v[i]}`);
}

/** `length` must be `expected`. */
export function sized(length: number, expected: number, name: string, what: string): void {
  if (length !== expected) throw new RangeError(`${name} must have ${what} (${expected}), got length ${length}`);
}
