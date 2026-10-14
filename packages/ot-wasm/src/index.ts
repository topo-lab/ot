/**
 * `@topolab/ot-wasm`: optimal transport on the CPU (a Rust core compiled to
 * WebAssembly, f64) and on WebGPU (`GpuSinkhorn`, f32).
 *
 * Call {@link load} once; the functions are then plain calls. Matrices are
 * row-major flat arrays (`M[i·m + j]`), point clouds are `{ coords, d }`.
 * Results are plain objects of typed arrays, numbers and booleans, so they
 * survive `postMessage` and `structuredClone` whole. A bad argument throws a
 * `TypeError` (wrong type) or a `RangeError` (out of range) whose message
 * names the parameter; a failure inside the engine throws an `Error`.
 *
 * @packageDocumentation
 */
import * as raw from "../pkg/ot_wasm.js";
import { need, onUnload, wasmMemory } from "./load.js";
import { bool, cloud, f64, kind, num, oneOf, options, sized, u32, vec } from "./check.js";
import type { PointCloud, Vec } from "./check.js";

export { load, unload, isLoaded } from "./load.js";
export type { LoadSource } from "./load.js";
export type { PointCloud, Vec } from "./check.js";

/** The version of the loaded module (equal to the package's). */
export function version(): string {
  need();
  return raw.version();
}

/**
 * A point cloud from one array of coordinates per point. Every row must have
 * the same positive length `d`.
 */
export function pointCloud(rows: ArrayLike<ArrayLike<number>>): PointCloud {
  if (rows === null || typeof rows !== "object" || typeof rows.length !== "number")
    throw new TypeError(`rows must be an array of rows, got ${kind(rows)}`);
  if (rows.length === 0) throw new RangeError("rows must hold at least one point");
  const first = rows[0];
  if (first === null || typeof first !== "object" || typeof first.length !== "number")
    throw new TypeError(`rows[0] must be an array of numbers, got ${kind(first)}`);
  const d = first.length;
  if (d === 0) throw new RangeError("rows[0] must have at least one coordinate");
  const coords = new Float64Array(rows.length * d);
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    if (row === null || typeof row !== "object" || typeof row.length !== "number")
      throw new TypeError(`rows[${i}] must be an array of numbers, got ${kind(row)}`);
    if (row.length !== d) throw new RangeError(`rows[${i}] has ${row.length} coordinates, rows[0] has ${d}`);
    for (let c = 0; c < d; c++) coords[i * d + c] = row[c];
  }
  return { coords, d };
}

// ---------------------------------------------------------------- costs

/** Ground costs of {@link pairwiseCost}. */
export type MetricName = "sqeuclidean" | "euclidean" | "minkowski";

/** Options of {@link pairwiseCost}. */
export interface PairwiseCostOptions {
  /**
   * `"sqeuclidean"` (default) `|x − y|²`, `"euclidean"` `|x − y|`, or
   * `"minkowski"` the Minkowski distance `|x − y|_p = (Σ_k |x_k − y_k|^p)^(1/p)`,
   * as in SciPy's `cdist` and POT's `ot.dist`. For the `W_p` ground cost
   * `|x − y|_p^p`, raise the entries to `p`.
   */
  metric?: MetricName;
  /** Minkowski exponent, finite and at least 1. Default 2. Read only for `"minkowski"`. */
  p?: number;
}

const METRICS = ["sqeuclidean", "euclidean", "minkowski"] as const;

/**
 * The `n × m` cost matrix between two point clouds of the same dimension.
 * Coordinates must be finite and every cost representable (points `1e200`
 * apart are an error for `"sqeuclidean"` and `"euclidean"`, whose squares
 * overflow, not `Infinity`; a Minkowski distance is an error only when it
 * exceeds the largest double itself).
 */
export function pairwiseCost(x: PointCloud, y: PointCloud, opts?: PairwiseCostOptions): Float64Array {
  need();
  cloud(x, "x");
  cloud(y, "y");
  if (y.d !== x.d) throw new RangeError(`y.d must equal x.d (${x.d}), got ${y.d}`);
  const o = options<PairwiseCostOptions>(opts, "opts");
  const metric = o.metric === undefined ? "sqeuclidean" : oneOf(o.metric, "metric", METRICS);
  const p = o.p === undefined ? 2 : num(o.p, "p");
  return raw.pairwise_cost(x.coords, y.coords, x.d, METRICS.indexOf(metric), metric === "minkowski" ? p : 2);
}

// ---------------------------------------------------------------- entropic OT

/** Options shared by the entropic solvers. */
export interface EntropicOptions {
  /** Entropic regularisation ε > 0, in cost units. Required. */
  reg: number;
  /** Most sweeps at the final ε (an integer ≥ 0). Default 10000. */
  maxIter?: number;
  /** Stopping tolerance on the L¹ marginal error, finite and ≥ 0. Default 1e-9 (1e-10 for {@link sinkhornUnbalanced}). */
  tol?: number;
  /** ε-scaling ratio in (0, 1), or 0 for none. Default 0.5. */
  epsilonScaling?: number;
}

/** Options of {@link sinkhorn}. */
export interface SinkhornOptions extends EntropicOptions {
  /** `"log"` (stabilised, default) or `"dense"` (multiplicative; falls back to the log domain on underflow). */
  method?: "log" | "dense";
  /** `"log"` only: over-relaxed sweeps (default `true`; the same fixed point in fewer sweeps). `false` runs plain sweeps. */
  overrelaxation?: boolean;
}

/** Result of {@link sinkhorn}. */
export interface SinkhornResult {
  /** Dual potential on the sources (length n). */
  f: Float64Array;
  /** Dual potential on the targets (length m). */
  g: Float64Array;
  /** Transport cost `⟨P, M⟩` of the entropic plan (no entropy term). */
  cost: number;
  /** Value of the dual objective. */
  dualValue: number;
  /** L¹ error of the plan's marginals at the end. */
  marginalError: number;
  /** Sweeps over all ε levels. */
  iterations: number;
  /** True exactly when the finite reported `marginalError` is at most `tol`.
   * `tol: 0` requires an evaluated floating-point zero, not exact real feasibility. */
  converged: boolean;
}

const METHODS = ["log", "dense"] as const;

/** Options read the same way by every entropic CPU solver. */
function entropic(o: Partial<EntropicOptions>, tol: number): [number, number, number, number] {
  const reg = num(o.reg, "reg");
  const maxIter = o.maxIter === undefined ? 10000 : u32(o.maxIter, "maxIter", 0);
  const t = o.tol === undefined ? tol : num(o.tol, "tol");
  const s = o.epsilonScaling === undefined ? 0.5 : num(o.epsilonScaling, "epsilonScaling");
  if (!(s === 0 || (s > 0 && s < 1))) throw new RangeError(`epsilonScaling must be 0 or in (0, 1), got ${s}`);
  return [reg, maxIter, t, s];
}

/**
 * Entropic OT between the weights `a` (length n) and `b` (length m) for the
 * cost matrix `M` (n × m); `a` and `b` need equal total mass. Check
 * `converged` before using the result.
 */
export function sinkhorn(a: Vec, b: Vec, M: Vec, opts: SinkhornOptions): SinkhornResult {
  need();
  const o = options<SinkhornOptions>(opts, "opts");
  const [reg, maxIter, tol, scaling] = entropic(o, 1e-9);
  const method = o.method === undefined ? "log" : oneOf(o.method, "method", METHODS);
  const over = o.overrelaxation === undefined || bool(o.overrelaxation, "overrelaxation");
  // [cost, dualValue, marginalError, iterations, converged, f (n), g (m)]
  const r = raw.sinkhorn_solve(f64(a, "a"), f64(b, "b"), f64(M, "M"), reg, maxIter, tol, scaling, method === "dense" ? 1 : over ? 0 : 2);
  const n = a.length;
  return { f: r.subarray(5, 5 + n), g: r.subarray(5 + n), cost: r[0], dualValue: r[1], marginalError: r[2], iterations: r[3], converged: r[4] === 1 };
}

/** The dense entropic plan `P_ij = a_i b_j exp((f_i + g_j − M_ij) / reg)` from the potentials of {@link sinkhorn} or {@link sinkhornUnbalanced}. */
export function sinkhornPlan(a: Vec, b: Vec, M: Vec, f: Vec, g: Vec, reg: number): Float64Array {
  need();
  const aa = f64(a, "a"), bb = f64(b, "b"), cost = f64(M, "M"), ff = f64(f, "f"), gg = f64(g, "g");
  const epsilon = num(reg, "reg"), n = aa.length, m = bb.length;
  if (n > 0 && m > 0 && n * m <= 256 && cost.length === n * m && ff.length === n && gg.length === m) {
    const len = 2 * (n + m) + cost.length;
    if (planScratch.length < len) planScratch = new Float64Array(len);
    planScratch.set(aa, 0);
    planScratch.set(bb, n);
    planScratch.set(cost, n + m);
    planScratch.set(ff, n + m + cost.length);
    planScratch.set(gg, 2 * n + m + cost.length);
    return raw.sinkhorn_plan_packed(planScratch.subarray(0, len), n, m, epsilon);
  }
  return raw.sinkhorn_plan(aa, bb, cost, ff, gg, epsilon);
}

// Small plans transfer one contiguous array instead of five wasm-bindgen
// allocations. Results are still copies; no input or WASM address is cached.
let planScratch = new Float64Array(0);
onUnload(() => { planScratch = new Float64Array(0); });

/** Result of {@link sinkhornDivergence}. */
export interface SinkhornDivergenceResult {
  /** `S_ε(α, β) = costXY − ½ costXX − ½ costYY` (transport-cost form). */
  divergence: number;
  /** Transport cost of the solve between `a` and `b`. */
  costXY: number;
  /** Transport cost of the solve of `a` with itself. */
  costXX: number;
  /** Transport cost of the solve of `b` with itself. */
  costYY: number;
  /** True only if all three solves converged. */
  converged: boolean;
  /** The largest L¹ marginal error of the three solves (`NaN` if any is `NaN`). */
  marginalError: number;
  /** Sweeps of the three solves together. */
  iterations: number;
}

/**
 * The Sinkhorn divergence `S_ε(α, β)` from the cost matrices between the
 * supports of `a` and `b` (`MXY`, n × m), of `a` with itself (`MXX`, n × n)
 * and of `b` with itself (`MYY`, m × m). Check `converged` (all three
 * solves) before using the value.
 */
export function sinkhornDivergence(a: Vec, b: Vec, MXY: Vec, MXX: Vec, MYY: Vec, opts: EntropicOptions): SinkhornDivergenceResult {
  need();
  const [reg, maxIter, tol, scaling] = entropic(options<EntropicOptions>(opts, "opts"), 1e-9);
  const [divergence, costXY, costXX, costYY, converged, marginalError, iterations] = raw.sinkhorn_divergence_detailed(
    f64(a, "a"), f64(b, "b"), f64(MXY, "MXY"), f64(MXX, "MXX"), f64(MYY, "MYY"), reg, maxIter, tol, scaling,
  );
  return { divergence, costXY, costXX, costYY, converged: converged === 1, marginalError, iterations };
}

/** Options of {@link sinkhornUnbalanced}. */
export interface UnbalancedOptions extends EntropicOptions {
  /** KL penalty ρ > 0 on each marginal (POT's `reg_m`); `Infinity` is balanced OT, which needs equal masses. Required. */
  regM: number;
}

/** Result of {@link sinkhornUnbalanced}. */
export interface UnbalancedResult {
  /** Dual potential on the sources (length n). */
  f: Float64Array;
  /** Dual potential on the targets (length m). */
  g: Float64Array;
  /** Transport cost `⟨P, M⟩` of the plan (no entropy or penalty terms). */
  cost: number;
  /** Total mass of the plan. */
  mass: number;
  /** Sweeps over all ε levels. */
  iterations: number;
  /** Whether the fixed-point residual met `tol` within `maxIter`. */
  converged: boolean;
}

/** KL-unbalanced entropic OT: the marginals of the plan are penalised by `regM` instead of fixed. */
export function sinkhornUnbalanced(a: Vec, b: Vec, M: Vec, opts: UnbalancedOptions): UnbalancedResult {
  need();
  const o = options<UnbalancedOptions>(opts, "opts");
  const [reg, maxIter, tol, scaling] = entropic(o, 1e-10);
  const regM = num(o.regM, "regM");
  // [cost, mass, iterations, converged, f (n), g (m)]
  const out = raw.unbalanced_solve(f64(a, "a"), f64(b, "b"), f64(M, "M"), reg, regM, maxIter, tol, scaling);
  const n = a.length;
  return { f: out.subarray(4, 4 + n), g: out.subarray(4 + n), cost: out[0], mass: out[1], iterations: out[2], converged: out[3] === 1 };
}

// ---------------------------------------------------------------- exact OT

/** Options of {@link emd}. */
export interface EmdOptions {
  /** Most network simplex pivots, a guard against a defect (reaching it throws an `Error`). 0 (default): `100 · (n + m) · max(n, m)`. */
  maxPivots?: number;
}

/** Result of {@link emd}: the optimal plan, sparse and dense, its cost and the dual potentials. */
export interface EmdResult {
  /** Optimal cost `⟨P, M⟩`. */
  cost: number;
  /** Network simplex pivots (0 when the assignment search solved the problem). */
  pivots: number;
  /** Flat indices `i·m + j` of the plan's non-zero entries, increasing; at most `n + m − 1` of them. */
  support: Uint32Array;
  /** The plan's entries at `support`. */
  mass: Float64Array;
  /** Dual potential on the sources (length n). */
  u: Float64Array;
  /** Dual potential on the targets (length m). */
  v: Float64Array;
  /** The dense plan (n × m). */
  plan: Float64Array;
}

/**
 * emd's scratch region in wasm memory: start (index of an f64) and length, reserved by `emd_reserve` and reused by
 * every call, and the view of the memory it is written and read through. Memory growth detaches the view's buffer
 * (its length drops to 0), and the view is then built again.
 */
let scratch = 0, scratchLen = 0, heap = new Float64Array(0);
onUnload(() => {
  scratch = 0;
  scratchLen = 0;
  heap = new Float64Array(0);
});
/** Scratch regions longer than this (f64 values, 512 KiB) are released after the call rather than kept. */
const KEEP = 1 << 16;

/**
 * Exact OT (the transportation LP) by network simplex, at any cost scale;
 * square problems up to n = 512 with equal masses are first solved as
 * assignments (Jonker–Volgenant shortest augmenting paths) and come with an
 * exact certificate of optimality (`pivots` is then 0). `a` and `b` need
 * equal total mass (relative 1e-9). The plan's marginals are `a` and `b`
 * when every mass is a whole multiple of the smallest positive one (uniform
 * masses), else within 2⁻⁵² Σa of them.
 *
 * One call writes `a`, `b` and `M` into a scratch region of wasm memory that
 * the module keeps (no allocation once it has the size), runs the solver
 * there and copies the result out once.
 */
export function emd(a: Vec, b: Vec, M: Vec, opts?: EmdOptions): EmdResult {
  need();
  vec(a, "a");
  vec(b, "b");
  vec(M, "M");
  const o = options<EmdOptions>(opts, "opts");
  const maxPivots = o.maxPivots === undefined ? 0 : u32(o.maxPivots, "maxPivots", 0);
  const n = a.length, m = b.length, l = M.length, len = n + m + l + 3 * (n + m) + 1;
  if (len > scratchLen) {
    scratch = raw.emd_reserve(len) >>> 3;
    scratchLen = len;
  }
  if (heap.length === 0) heap = new Float64Array(wasmMemory().buffer);
  heap.set(a, scratch);
  heap.set(b, scratch + n);
  heap.set(M, scratch + n + m);
  const k = raw.emd_run(n, m, l, maxPivots);
  if (k < 0) {
    const message = raw.emd_error();
    if (scratchLen > KEEP) {
      raw.emd_reserve(0);
      scratchLen = 0;
    }
    throw k === -1 ? new RangeError(message) : new Error(message);
  }
  // the solve may have grown the memory
  if (heap.length === 0) heap = new Float64Array(wasmMemory().buffer);
  // [cost, pivots, k, support (k), mass (k), u (n), v (m)]
  const s = scratch + n + m + l;
  // The arrays are views of one buffer, [mass | u | v | plan] then support:
  // one allocation instead of four (at n = 8, 0.67 µs a call instead of 0.80).
  const f = k + n + m + n * m;
  const buffer = new ArrayBuffer(8 * f + 4 * k);
  const values = new Float64Array(buffer, 0, f);
  values.set(heap.subarray(s + 3 + k, s + 3 + 2 * k + n + m));
  const support = new Uint32Array(buffer, 8 * f, k);
  const mass = values.subarray(0, k), plan = values.subarray(k + n + m);
  for (let t = 0; t < k; t++) {
    const e = heap[s + 3 + t];
    support[t] = e;
    plan[e] = mass[t];
  }
  const result = { cost: heap[s], pivots: heap[s + 1], support, mass, u: values.subarray(k, k + n), v: values.subarray(k + n, k + n + m), plan };
  if (scratchLen > KEEP) {
    raw.emd_reserve(0);
    scratchLen = 0;
  }
  return result;
}

/** What {@link emdVerify} reads: a dense plan, its reported cost and the potentials (an {@link EmdResult}, or one built by hand). */
export interface EmdPlan {
  /** The dense plan (n × m). */
  plan: ArrayLike<number>;
  /** The reported cost. */
  cost: number;
  /** Dual potential on the sources (length n). */
  u: ArrayLike<number>;
  /** Dual potential on the targets (length m). */
  v: ArrayLike<number>;
}

/** Options of {@link emdVerify}. */
export interface EmdVerifyOptions {
  /** Tolerance, finite and ≥ 0. Default 1e-9. */
  tol?: number;
}

/** Result of {@link emdVerify}. */
export interface EmdVerification {
  /** Whether the certificate holds at `tol`. */
  ok: boolean;
  /** The first violated condition, naming the field; `""` when `ok`. */
  reason: string;
}

/** Whether every entry is finite. */
const allFinite = (v: ArrayLike<number>): boolean => {
  for (let i = 0; i < v.length; i++) if (!Number.isFinite(v[i])) return false;
  return true;
};

/** The total of valid weights (finite, non-negative, positive finite total), else NaN. */
const weightTotal = (w: ArrayLike<number>): number => {
  let s = 0;
  for (let i = 0; i < w.length; i++) {
    if (!(w[i] >= 0) || !Number.isFinite(w[i])) return NaN;
    s += w[i];
  }
  return s > 0 && Number.isFinite(s) ? s : NaN;
};

/** An array-like of numbers (a field of the result under test). */
const arrayLike = (v: unknown): v is ArrayLike<number> => Array.isArray(v) || (ArrayBuffer.isView(v) && !(v instanceof DataView));

/**
 * Check the LP-duality certificate of an {@link emd} result, in TypeScript,
 * without running the solver's code.
 *
 * With `b' = b · Σa/Σb`, the plan's marginals `r`, `c`, reduced costs
 * `R_ij = M_ij − u_i − v_j` (evaluated with error-free sums),
 * `S = Σ P_ij |M_ij|`, `G = Σ P_ij |R_ij|` and
 * `V = Σ min(r_i, c_j) · max(0, −R_ij − tol·|M_ij|)`, the certificate holds
 * when the shapes match, `M`, `plan`, `u`, `v` and `cost` are finite,
 * `|r_i − a_i| < tol`, `|c_j − b'_j| < tol`, `P ≥ 0`,
 * `|⟨P, M⟩ − cost| ≤ tol·S` and `G + V ≤ tol·S`. Then every plan `Q` with
 * the marginals of `P` has `⟨P, M⟩ ≤ ⟨Q, M⟩ + tol·(S + ⟨Q, |M|⟩)`.
 *
 * The problem is checked as by {@link emd}: weights that are not finite and
 * non-negative with a positive finite total, masses that differ by more
 * than a relative 1e-9, and a `tol` that is not finite and non-negative
 * throw a `RangeError`. A defect of `result`'s values (a non-finite entry,
 * a wrong length, a negative plan entry) is a violation, never an exception.
 */
export function emdVerify(a: Vec, b: Vec, M: Vec, result: EmdPlan, opts?: EmdVerifyOptions): EmdVerification {
  vec(a, "a");
  vec(b, "b");
  vec(M, "M");
  const o = options<EmdVerifyOptions>(opts, "opts");
  const tol = o.tol === undefined ? 1e-9 : num(o.tol, "tol");
  if (!(tol >= 0) || !Number.isFinite(tol)) throw new RangeError(`tol must be finite and non-negative, got ${tol}`);
  if (result === null || typeof result !== "object") throw new TypeError(`result must be an emd result, got ${kind(result)}`);
  for (const f of ["plan", "u", "v"] as const)
    if (!arrayLike(result[f])) throw new TypeError(`result.${f} must be an array of numbers, got ${kind(result[f])}`);
  num(result.cost, "result.cost");
  const sa = weightTotal(a), sb = weightTotal(b);
  if (!(sa > 0)) throw new RangeError("a: weights must be finite and non-negative with a positive finite total");
  if (!(sb > 0)) throw new RangeError("b: weights must be finite and non-negative with a positive finite total");
  // ot_core::util::MASS_TOL, independent of the certificate's `tol`
  if (Math.abs(sa - sb) > 1e-9 * Math.max(sa, sb, 1e-300)) throw new RangeError(`balanced OT needs equal mass: sum(a)=${sa}, sum(b)=${sb}`);
  const n = a.length, m = b.length;
  sized(M.length, n * m, "M", "length a.length · b.length");
  if (!allFinite(M)) throw new RangeError("M: cost matrix must be finite");
  const reason = violation(a, b, M, result, tol, sa / sb);
  return { ok: reason === "", reason };
}

/** The first violated condition of the certificate (`""` when it holds); a pure TypeScript re-statement of `ot_core::emd::verify`. */
function violation(a: Vec, b: Vec, M: Vec, r: EmdPlan, tol: number, scale: number): string {
  const n = a.length, m = b.length;
  if (r.plan.length !== n * m) return `plan: expected length ${n * m}, got ${r.plan.length}`;
  if (r.u.length !== n) return `u: expected length ${n}, got ${r.u.length}`;
  if (r.v.length !== m) return `v: expected length ${m}, got ${r.v.length}`;
  if (!allFinite(r.plan)) return "plan contains a non-finite entry";
  if (!allFinite(r.u)) return "potential u contains a non-finite entry";
  if (!allFinite(r.v)) return "potential v contains a non-finite entry";
  if (!Number.isFinite(r.cost)) return `reported cost ${r.cost} is not finite`;
  const rows = new Float64Array(n), cols = new Float64Array(m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { rows[i] += r.plan[i * m + j]; cols[j] += r.plan[i * m + j]; }
  for (let i = 0; i < n; i++) if (!(Math.abs(rows[i] - a[i]) < tol)) return `row marginal ${i}: ${rows[i]} vs ${a[i]}`;
  for (let j = 0; j < m; j++) {
    const target = b[j] * scale;
    if (!(Math.abs(cols[j] - target) < tol)) return `column marginal ${j}: ${cols[j]} vs ${target}`;
  }
  let primal = 0, s = 0, g = 0, viol = 0, worst = 0, wi = 0, wj = 0, wrc = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    const p = r.plan[i * m + j], c = M[i * m + j];
    if (!(p >= 0)) return `negative plan entry at (${i},${j})`;
    // M − u − v as s2 + (e1 + e2) from two error-free sums (TwoSum)
    const s1 = c - r.u[i], t1 = s1 - c, e1 = (c - (s1 - t1)) + (-r.u[i] - t1);
    const s2 = s1 - r.v[j], t2 = s2 - s1, e2 = (s1 - (s2 - t2)) + (-r.v[j] - t2);
    const rc = s2 + (e1 + e2);
    primal += p * c;
    s += p * Math.abs(c);
    g += p * Math.abs(rc);
    const w = Math.min(rows[i], cols[j]) * (-rc - tol * Math.abs(c));
    if (w > 0) {
      viol += w;
      if (w > worst) { worst = w; wi = i; wj = j; wrc = rc; }
    }
  }
  if (!(Math.abs(primal - r.cost) <= tol * s)) return `reported cost ${r.cost} differs from <P,M> = ${primal}`;
  if (!(g + viol <= tol * s)) {
    const sums = `slackness ${g.toExponential()} + violations ${viol.toExponential()} > tol·S = ${(tol * s).toExponential()}`;
    return viol > g ? `dual infeasible at (${wi},${wj}): M − u − v = ${wrc.toExponential()}; ${sums}` : `duality gap: ${sums}`;
  }
  return "";
}

// ---------------------------------------------------------------- 1-D and sliced

/** Options of {@link wasserstein1d}. */
export interface Wasserstein1dOptions {
  /** Weights of `x` (default uniform); normalised internally, so any positive total. */
  a?: Vec;
  /** Weights of `y` (default uniform); normalised internally. */
  b?: Vec;
  /** Ground-cost exponent `p`, finite and ≥ 1. Default 1 (POT's `wasserstein_1d`). */
  p?: number;
}

/** Uniform weights for `n` points (normalised by the engine). */
const uniform = (n: number): Float64Array => new Float64Array(n).fill(1);

/**
 * `W_p^p`, the optimal cost for the ground cost `|x − y|^p`, between weighted
 * point sets on the line: the p-th power of the distance, as POT's
 * `wasserstein_1d` returns it (take the p-th root for `W_p`).
 */
export function wasserstein1d(x: Vec, y: Vec, opts?: Wasserstein1dOptions): number {
  need();
  const X = f64(x, "x"), Y = f64(y, "y");
  const o = options<Wasserstein1dOptions>(opts, "opts");
  const A = o.a === undefined ? uniform(X.length) : f64(o.a, "a");
  const B = o.b === undefined ? uniform(Y.length) : f64(o.b, "b");
  sized(A.length, X.length, "a", "one weight per value of x");
  sized(B.length, Y.length, "b", "one weight per value of y");
  return raw.wasserstein_1d_solve(X, Y, A, B, o.p === undefined ? 1 : num(o.p, "p"));
}

/** Options of {@link slicedWasserstein}. */
export interface SlicedWassersteinOptions {
  /** Unit directions, `count × d` row-major (from {@link randomDirections}, or your own). Required. */
  projections: Vec;
  /** Weights of `x` (default uniform); normalised internally. */
  a?: Vec;
  /** Weights of `y` (default uniform); normalised internally. */
  b?: Vec;
  /** Ground-cost exponent `p`, finite and ≥ 1. Default 2 (POT's `sliced_wasserstein_distance`). */
  p?: number;
}

/**
 * The sliced Wasserstein distance `( mean over the directions of W_p^p )^(1/p)`
 * between two point clouds, over the given unit directions: a distance, as
 * POT's `sliced_wasserstein_distance` returns it.
 */
export function slicedWasserstein(x: PointCloud, y: PointCloud, opts: SlicedWassersteinOptions): number {
  need();
  const n = cloud(x, "x"), m = cloud(y, "y");
  if (y.d !== x.d) throw new RangeError(`y.d must equal x.d (${x.d}), got ${y.d}`);
  const o = options<SlicedWassersteinOptions>(opts, "opts");
  const P = f64(o.projections, "projections");
  if (P.length === 0 || P.length % x.d !== 0) throw new RangeError(`projections must hold a positive whole number of directions of ${x.d} coordinates, got length ${P.length}`);
  const A = o.a === undefined ? uniform(n) : f64(o.a, "a");
  const B = o.b === undefined ? uniform(m) : f64(o.b, "b");
  sized(A.length, n, "a", "one weight per point of x");
  sized(B.length, m, "b", "one weight per point of y");
  return raw.sliced_wasserstein_solve(x.coords, y.coords, x.d, A, B, P, o.p === undefined ? 2 : num(o.p, "p"));
}

/** Options of {@link randomDirections}. */
export interface RandomDirectionsOptions {
  /** Seed, any safe integer (taken modulo 2³²). Default 1. */
  seed?: number;
}

/**
 * `count` unit directions in `d` dimensions, uniform on the sphere and
 * reproducible from `seed`, as a `count × d` row-major array (the
 * `projections` of {@link slicedWasserstein}). d = 2 normalises a uniform
 * point of the unit disc; d = 3 maps it to the sphere by Marsaglia's method
 * (Marsaglia 1972, Ann. Math. Stat. 43(2):645); d ≥ 4 normalises standard
 * normals from the polar method (Marsaglia & Bray 1964); d = 1 gives ±1.
 * Disc points are drawn by rejection from pairs of 32-bit outputs of
 * xoshiro128** (Blackman & Vigna 2021, ACM TOMS 47(4):36) scaled to
 * [−1, 1), seeded by splitmix32. `count · d` must be at most 2³¹ − 1.
 */
export function randomDirections(count: number, d: number, opts?: RandomDirectionsOptions): Float64Array {
  u32(count, "count", 1);
  u32(d, "d", 1);
  const o = options<RandomDirectionsOptions>(opts, "opts");
  const seed = o.seed === undefined ? 1 : num(o.seed, "seed");
  if (!Number.isSafeInteger(seed)) throw new RangeError(`seed must be a safe integer, got ${seed}`);
  if (count * d > 0x7fffffff) throw new RangeError(`count · d must be at most 2147483647, got ${count} · ${d}`);
  // The generator state lives in locals and its step is written out where it
  // is used: captured by a closure it would live on the heap, which measured
  // 3× slower.
  const st = new Int32Array(4);
  let sm = seed >>> 0;
  for (let i = 0; i < 4; i++) {
    sm = (sm + 0x9e3779b9) | 0;
    let z = Math.imul(sm ^ (sm >>> 16), 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    st[i] = z ^ (z >>> 16);
  }
  let s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
  if ((s0 | s1 | s2 | s3) === 0) s0 = 1;
  const out = new Float64Array(count * d);
  let x = 0, y = 0, q = 0, t = 0, r = 0;
  if (d <= 3) {
    for (let k = 0; k < count; k++) {
      do {
        t = Math.imul(s1, 5);
        r = Math.imul((t << 7) | (t >>> 25), 9);
        t = s1 << 9;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = (s3 << 11) | (s3 >>> 21);
        x = r * 4.656612873077393e-10;
        t = Math.imul(s1, 5);
        r = Math.imul((t << 7) | (t >>> 25), 9);
        t = s1 << 9;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = (s3 << 11) | (s3 >>> 21);
        y = r * 4.656612873077393e-10;
        q = x * x + y * y;
      } while (q >= 1 || q === 0);
      if (d === 3) {
        const h = 2 * Math.sqrt(1 - q);
        out[3 * k] = x * h;
        out[3 * k + 1] = y * h;
        out[3 * k + 2] = 1 - 2 * q;
      } else if (d === 2) {
        const w = 1 / Math.sqrt(q);
        out[2 * k] = x * w;
        out[2 * k + 1] = y * w;
      } else if (d === 1) {
        out[k] = x < 0 ? -1 : 1;
      }
    }
    return out;
  }
  let spare = 0, haveSpare = false;
  for (let k = 0; k < count; k++) {
    const base = k * d;
    let n2 = 0;
    for (let c = 0; c < d; c++) {
      let z: number;
      if (haveSpare) {
        z = spare;
        haveSpare = false;
      } else {
        do {
          t = Math.imul(s1, 5);
          r = Math.imul((t << 7) | (t >>> 25), 9);
          t = s1 << 9;
          s2 ^= s0;
          s3 ^= s1;
          s1 ^= s2;
          s0 ^= s3;
          s2 ^= t;
          s3 = (s3 << 11) | (s3 >>> 21);
          x = r * 4.656612873077393e-10;
          t = Math.imul(s1, 5);
          r = Math.imul((t << 7) | (t >>> 25), 9);
          t = s1 << 9;
          s2 ^= s0;
          s3 ^= s1;
          s1 ^= s2;
          s0 ^= s3;
          s2 ^= t;
          s3 = (s3 << 11) | (s3 >>> 21);
          y = r * 4.656612873077393e-10;
          q = x * x + y * y;
        } while (q >= 1 || q === 0);
        const f = Math.sqrt((-2 * Math.log(q)) / q);
        z = x * f;
        spare = y * f;
        haveSpare = true;
      }
      out[base + c] = z;
      n2 += z * z;
    }
    const w = 1 / Math.sqrt(n2);
    for (let c = 0; c < d; c++) out[base + c] *= w;
  }
  return out;
}

// ---------------------------------------------------------------- barycenters and Gromov–Wasserstein

/** Options of {@link barycenter}. */
export interface BarycenterOptions {
  /** Entropic regularisation ε > 0. Required. */
  reg: number;
  /** Most iterations (an integer ≥ 1). Default 10000. */
  maxIter?: number;
  /** Tolerance on both the histogram change and the coupling residual, finite and ≥ 0. Default 1e-10. */
  tol?: number;
  /** **Experimental**: debiased barycenter (Janati et al. 2020). Default `false` (plain IBP). */
  debiased?: boolean;
}

/** Result of {@link barycenter}. */
export interface BarycenterResult {
  /** The last iterate (length `n`): a solution only when `converged`. */
  barycenter: Float64Array;
  /** Iterations performed. */
  iterations: number;
  /** True only when `change` and `residual` both met `tol`. */
  converged: boolean;
  /** L¹ change of the histogram in the last iteration; `Infinity` after a single one. */
  change: number;
  /** Largest L¹ marginal residual of the couplings (and, debiased, of the self-coupling) at the returned iterate. */
  residual: number;
}

/**
 * Fixed-support entropic barycenter of `k` histograms on `n` points: `hists`
 * is `k × n` row-major, all of one mass; `M` is the `n × n` cost matrix and
 * `weights` (length k) weigh the histograms. Plain IBP is stable;
 * `debiased: true` is experimental (it is not under the 1e-7 POT claim).
 * Check `converged`: an exhausted `maxIter` returns the last iterate.
 */
export function barycenter(hists: Vec, n: number, M: Vec, weights: Vec, opts: BarycenterOptions): BarycenterResult {
  need();
  u32(n, "n", 1);
  const o = options<BarycenterOptions>(opts, "opts");
  const reg = num(o.reg, "reg");
  const maxIter = o.maxIter === undefined ? 10000 : u32(o.maxIter, "maxIter", 1);
  const tol = o.tol === undefined ? 1e-10 : num(o.tol, "tol");
  const debiased = o.debiased !== undefined && bool(o.debiased, "debiased");
  // [iterations, converged, change, residual, barycenter (n)]
  const out = raw.barycenter_detailed(f64(hists, "hists"), n, f64(M, "M"), f64(weights, "weights"), reg, maxIter, tol, debiased);
  return { iterations: out[0], converged: out[1] === 1, change: out[2], residual: out[3], barycenter: out.subarray(4) };
}

/** Options of {@link gromovWasserstein}. */
export interface GromovOptions {
  /** Entropic regularisation ε > 0 of the inner Sinkhorn solves. Required. */
  reg: number;
  /** Most outer iterations (an integer ≥ 0). Default 1000. */
  maxIter?: number;
  /** Stop when the Frobenius norm of the plan's change is at most `tol` (finite, ≥ 0). Default 1e-9. */
  tol?: number;
  /** Most sweeps of each inner Sinkhorn solve (an integer ≥ 0). Default 1000. */
  innerMaxIter?: number;
  /** A coupling of `a` and `b` (n × m) to start from instead of `a bᵀ / Σa`; different starts can reach different stationary points. */
  initialPlan?: Vec;
}

/** Result of {@link gromovWasserstein}. */
export interface GromovResult {
  /** The square-loss objective `Σ (C1_ik − C2_jl)² P_ij P_kl` at the returned plan (not its square root). */
  cost: number;
  /** The coupling (n × m). */
  plan: Float64Array;
  /** Outer iterations. */
  iterations: number;
  /** An f64 outer step met `tol` with a converged inner solve and a feasible plan; a local result, not a global optimum. */
  converged: boolean;
  /** Frobenius norm of the last outer step; `Infinity` when none ran. */
  change: number;
  /** Largest L¹ error of the plan's row and column marginals. */
  marginalError: number;
}

/**
 * Entropic Gromov–Wasserstein (experimental) between the symmetric structure
 * matrices `C1` (n × n, weights `a`) and `C2` (m × m, weights `b`), in POT's
 * argument order. A non-convex problem: the result is a stationary point
 * that depends on the start. `innerMaxIter` bounds each inner Sinkhorn
 * solve, and an exhausted one keeps `converged` false.
 */
export function gromovWasserstein(C1: Vec, C2: Vec, a: Vec, b: Vec, opts: GromovOptions): GromovResult {
  need();
  const o = options<GromovOptions>(opts, "opts");
  const reg = num(o.reg, "reg");
  const maxIter = o.maxIter === undefined ? 1000 : u32(o.maxIter, "maxIter", 0);
  const tol = o.tol === undefined ? 1e-9 : num(o.tol, "tol");
  const innerMaxIter = o.innerMaxIter === undefined ? 1000 : u32(o.innerMaxIter, "innerMaxIter", 0);
  const initialPlan = o.initialPlan === undefined ? new Float64Array(0) : f64(o.initialPlan, "initialPlan");
  // [cost, iterations, converged, change, marginalError, plan (n·m)]
  const out = raw.gromov_detailed(f64(C1, "C1"), f64(C2, "C2"), f64(a, "a"), f64(b, "b"), reg, maxIter, tol, innerMaxIter, initialPlan);
  return { cost: out[0], iterations: out[1], converged: out[2] === 1, change: out[3], marginalError: out[4], plan: out.subarray(5) };
}

// ---------------------------------------------------------------- persistence diagrams

/** Options of {@link diagramWasserstein}. */
export interface DiagramWassersteinOptions {
  /** The Wasserstein order q, finite and ≥ 1. Required: GUDHI defaults to 1, Dionysus and giotto-tda to 2. */
  order: number;
  /** The ground metric `L_p` between points, ≥ 1 or `Infinity`. Default `Infinity` (GUDHI's). */
  internalP?: number;
}

/** Result of the diagram distances. */
export interface DiagramMatching {
  /** The distance; `Infinity` when the essential parts cannot be matched. */
  distance: number;
  /** Matched pairs as `[i0, j0, i1, j1, …]` (indices of points of `D` and `E`), `-1` for the diagonal. Empty when `distance` is `Infinity`. */
  matching: Int32Array;
}

const unpackMatching = (out: Float64Array): DiagramMatching => ({ distance: out[0], matching: Int32Array.from(out.subarray(1)) });

/**
 * Dense finite-point costs are limited to 16,777,216 entries (128 MiB);
 * larger requests throw `RangeError` before allocation.
 *
 * The exact Wasserstein distance of order `order` between two persistence
 * diagrams of one homology dimension, each a flat `[birth, death, …]`
 * array. Essential points (`death = Infinity`) are matched among their own
 * kind by their finite coordinate; differing counts give `Infinity` (as
 * GUDHI and Hera).
 */
export function diagramWasserstein(D: Vec, E: Vec, opts: DiagramWassersteinOptions): DiagramMatching {
  need();
  const o = options<DiagramWassersteinOptions>(opts, "opts");
  const order = num(o.order, "order");
  const internalP = o.internalP === undefined ? Infinity : num(o.internalP, "internalP");
  return unpackMatching(raw.persistence_wasserstein(f64(D, "D"), f64(E, "E"), order, internalP));
}

/** The exact bottleneck distance (L∞ ground metric) between two persistence diagrams of one homology dimension, with an optimal matching. */
export function diagramBottleneck(D: Vec, E: Vec): DiagramMatching {
  need();
  return unpackMatching(raw.persistence_bottleneck(f64(D, "D"), f64(E, "E")));
}

// ---------------------------------------------------------------- WebGPU

export { GpuSinkhorn } from "../gpu/sinkhorn.js";
export type { GpuSinkhornOptions, GpuSinkhornProblem, GpuSinkhornResult } from "../gpu/sinkhorn.js";
