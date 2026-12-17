/**
 * `@topolab/ot`: optimal transport on the CPU (a Rust core compiled to
 * WebAssembly, f64) and on WebGPU (`GpuSinkhorn`, f32).
 *
 * Call {@link load} once; the functions are then plain calls. Matrices are
 * row-major flat arrays (`M[i·m + j]`), point clouds are `{ coords, d }`.
 * Results are plain objects of typed arrays, numbers and booleans, so they
 * survive `postMessage` and `structuredClone` whole. A bad argument throws a
 * `TypeError` (wrong type, or an unknown key of an options or input object)
 * or a `RangeError` (out of range) whose message names the parameter; a
 * failure inside the engine throws an `Error`.
 *
 * @packageDocumentation
 */
import * as raw from "../pkg/ot_wasm.js";
import { need, onUnload, wasmMemory } from "./load.js";
import { bool, cloud, f64, finite, kind, known, num, oneOf, options, sized, typedName, u32, vec } from "./check.js";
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
    for (let c = 0; c < d; c++) {
      const x: unknown = row[c];
      if (typeof x !== "number") throw new TypeError(`rows[${i}][${c}] must be a number, got ${c in (row as object) ? kind(x) : "a hole"}`);
      coords[i * d + c] = x;
    }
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
 * Coordinates must be finite and every cost representable. Points `1e200`
 * apart have a finite Euclidean distance but their squared distance overflows.
 */
export function pairwiseCost(x: PointCloud, y: PointCloud, opts?: PairwiseCostOptions): Float64Array {
  need();
  cloud(x, "x", "pairwiseCost");
  cloud(y, "y", "pairwiseCost");
  if (y.d !== x.d) throw new RangeError(`y.d must equal x.d (${x.d}), got ${y.d}`);
  finite(x.coords, "x.coords");
  finite(y.coords, "y.coords");
  const o = options<PairwiseCostOptions>(opts, "opts", "pairwiseCost", ["metric", "p"]);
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
  /**
   * Stopping tolerance, finite and ≥ 0. {@link sinkhorn} and {@link sinkhornDivergence} stop when the L¹ marginal
   * error is at most `tol` (default 1e-9); {@link sinkhornUnbalanced}, whose marginals are penalised rather than
   * prescribed, stops when a sweep at the final ε moves no potential by more than `tol · ε` (default 1e-10).
   */
  tol?: number;
  /**
   * ε-scaling ratio in (0, 1), or 0 for none. Default 0.5. Over-relaxed solves
   * skip the schedule when the cost spread is below 1500 ε; {@link sinkhorn}
   * returns to it if the cold start stalls (see
   * https://topolab.ai/ot/docs/guides/sinkhorn-cpu/#the-algorithm).
   */
  epsilonScaling?: number;
}

/** Options of {@link sinkhorn}. */
export interface SinkhornOptions extends EntropicOptions {
  /**
   * `"sinkhornStabilized"` (default). Stabilized Sinkhorn scaling with absorption into the potentials and a log-domain fallback.
   * `"sinkhornKnopp"`. Sinkhorn–Knopp multiplicative scaling of exp(−C/ε), with optional overrelaxation and a log-domain fallback for a vanishing kernel row or column.
   */
  method?: "sinkhornStabilized" | "sinkhornKnopp";
  /** Over-relaxed sweeps at the target ε (default `true`; the same fixed point in fewer sweeps). `false` runs plain sweeps. */
  overrelaxation?: boolean;
}

/** Result of {@link sinkhorn}. */
export interface SinkhornResult {
  /** Dual potential on the sources (length n). */
  f: Float64Array;
  /** Dual potential on the targets (length m). */
  g: Float64Array;
  /** Transport cost `⟨P, M⟩` of the entropic plan (no entropy term). */
  transportCost: number;
  /**
   * Generalized KL dual ⟨a,f⟩ + ⟨b,g⟩ − ε(ΣP − Σa·Σb) at the returned potentials.
   */
  dualValue: number;
  /** L¹ error of the plan's marginals at the end. */
  marginalError: number;
  /** Sweeps over all ε levels. */
  iterations: number;
  /** True exactly when the finite reported `marginalError` is at most `tol` and `transportCost` and `dualValue` are finite
   * (a cost that overflows is not a result).
   * The residual uses `sinkhornPlan` arithmetic and sequential marginal sums.
   * `tol: 0` requires an evaluated floating-point zero, not exact real feasibility. */
  converged: boolean;
}

const METHODS = ["sinkhornStabilized", "sinkhornKnopp"] as const;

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
  const o = options<SinkhornOptions>(opts, "opts", "sinkhorn", ["reg", "maxIter", "tol", "epsilonScaling", "method", "overrelaxation"]);
  const [reg, maxIter, tol, scaling] = entropic(o, 1e-9);
  const method = o.method === undefined ? "sinkhornStabilized" : oneOf(o.method, "method", METHODS);
  const over = o.overrelaxation === undefined || bool(o.overrelaxation, "overrelaxation");
  // [cost, dualValue, marginalError, iterations, converged, f (n), g (m)]
  const r = raw.sinkhorn_solve(f64(a, "a"), f64(b, "b"), f64(M, "M"), reg, maxIter, tol, scaling, method === "sinkhornKnopp" ? (over ? 1 : 3) : over ? 0 : 2);
  const n = a.length;
  return { f: r.subarray(5, 5 + n), g: r.subarray(5 + n), transportCost: r[0], dualValue: r[1], marginalError: r[2], iterations: r[3], converged: r[4] === 1 };
}

/**
 * The dense entropic plan `P_ij = a_i b_j exp((f_i + g_j − M_ij) / reg)` from the potentials of {@link sinkhorn} or
 * {@link sinkhornUnbalanced}. The potentials and `M` must be finite (a `RangeError` names the first entry that is not),
 * `a` and `b` finite and non-negative, and `reg` positive and finite, as for the solvers. A plan entry that overflows (finite potentials too large for this `M` and
 * `reg`, such as `f = [1e300, 0]`) is a `RangeError` too, not `Infinity`.
 */
export function sinkhornPlan(a: Vec, b: Vec, M: Vec, f: Vec, g: Vec, reg: number): Float64Array {
  need();
  const aa = f64(a, "a"), bb = f64(b, "b"), cost = f64(M, "M"), ff = f64(f, "f"), gg = f64(g, "g");
  finite(ff, "f");
  finite(gg, "g");
  finite(cost, "M");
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
  /** Half the Sinkhorn loss, `costXY − ½ costXX − ½ costYY`. */
  divergence: number;
  /** Transport cost of the solve between `a` and `b`. */
  costXY: number;
  /** Transport cost of the solve of `a` with itself. */
  costXX: number;
  /** Transport cost of the solve of `b` with itself. */
  costYY: number;
  /** True only if all three solves converged and `divergence` is finite. */
  converged: boolean;
  /** The largest L¹ marginal error of the three solves (`NaN` if any is `NaN`). */
  marginalError: number;
  /** Sweeps of the three solves together. */
  iterations: number;
}

/**
 * Returns half the Sinkhorn loss `W̄_{c,ε}` [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018),
 * `OT_ε(α, β) − ½ OT_ε(α, α) − ½ OT_ε(β, β)`,
 * from the cost matrices between the supports of `a` and `b` (`MXY`, n × m),
 * of `a` with itself (`MXX`, n × n) and of `b` with itself (`MYY`, m × m).
 * Each `OT_ε` is the sharp Sinkhorn cost `⟨P, C⟩` of the entropic plan,
 * matching POT's `sinkhorn2`. Check `converged` (all three
 * solves) before using the value.
 */
export function sinkhornDivergence(a: Vec, b: Vec, MXY: Vec, MXX: Vec, MYY: Vec, opts: EntropicOptions): SinkhornDivergenceResult {
  need();
  const [reg, maxIter, tol, scaling] = entropic(options<EntropicOptions>(opts, "opts", "sinkhornDivergence", ["reg", "maxIter", "tol", "epsilonScaling"]), 1e-9);
  const [divergence, costXY, costXX, costYY, converged, marginalError, iterations] = raw.sinkhorn_divergence_detailed(
    f64(a, "a"), f64(b, "b"), f64(MXY, "MXY"), f64(MXX, "MXX"), f64(MYY, "MYY"), reg, maxIter, tol, scaling,
  );
  return { divergence, costXY, costXX, costYY, converged: converged === 1, marginalError, iterations };
}

/** Options of {@link sinkhornUnbalanced}. */
export interface UnbalancedOptions extends EntropicOptions {
  /** KL penalty ρ > 0 on each marginal (POT's `reg_m`); `Infinity` is balanced OT, which needs equal masses. Required. */
  regM: number;
  /**
   * Stop when a sweep at the final ε moves no potential (`f` or `g`) by more than `tol · ε`, finite and ≥ 0.
   * The marginals are penalised, not prescribed, so this is a fixed-point residual, not a marginal error. Default 1e-10.
   */
  tol?: number;
}

/** Result of {@link sinkhornUnbalanced}. */
export interface UnbalancedResult {
  /** Dual potential on the sources (length n). */
  f: Float64Array;
  /** Dual potential on the targets (length m). */
  g: Float64Array;
  /** Transport cost `⟨P, M⟩` of the plan (no entropy or penalty terms). */
  transportCost: number;
  /** Total mass of the plan. */
  mass: number;
  /** Sweeps over all ε levels. */
  iterations: number;
  /**
   * Whether a sweep at the final ε moved no potential by more than `tol · ε` within `maxIter` sweeps there, with a
   * finite `transportCost`, `mass`, `f` and `g`, and potentials that resolve ε: `max |f_i| + max |g_j| < 2⁵² · reg` over the
   * points of positive weight. Beyond that the rounding of the potentials alone is of the order of `reg`, so the plan is not
   * determined and a sweep can stop moving them far from the solution; this happens for `reg / max(M)` below about
   * 1e-16, and for a very large `regM` with unequal masses. Such a run returns its last iterate with `converged: false`,
   * as {@link sinkhorn} does.
   */
  converged: boolean;
}

/** KL-unbalanced entropic OT: the marginals of the plan are penalised by `regM` instead of fixed. */
export function sinkhornUnbalanced(a: Vec, b: Vec, M: Vec, opts: UnbalancedOptions): UnbalancedResult {
  need();
  const o = options<UnbalancedOptions>(opts, "opts", "sinkhornUnbalanced", ["reg", "maxIter", "tol", "epsilonScaling", "regM"]);
  const [reg, maxIter, tol, scaling] = entropic(o, 1e-10);
  const regM = num(o.regM, "regM");
  // [cost, mass, iterations, converged, f (n), g (m)]
  const out = raw.unbalanced_solve(f64(a, "a"), f64(b, "b"), f64(M, "M"), reg, regM, maxIter, tol, scaling);
  const n = a.length;
  return { f: out.subarray(4, 4 + n), g: out.subarray(4 + n), transportCost: out[0], mass: out[1], iterations: out[2], converged: out[3] === 1 };
}

// ---------------------------------------------------------------- exact OT

/** Options of {@link emd}. */
export interface EmdOptions {
  /** Needing more simplex pivots throws an `Error`. The default `0` selects `max(1000, 100 · (n + m) · max(n, m))`. */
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
 * Exact OT (the transportation LP) by network simplex. The solver rescales extreme costs
 * by powers of two. A `RangeError` reports an unrepresentable result or failed arithmetic
 * in the optimality check. Square problems up to n = 512 with equal masses are first solved as
 * assignments (shortest augmenting paths ([8](https://topolab.ai/ot/docs/references/#jonker-and-volgenant-1987)))
 * and come with an exact certificate of optimality (`pivots` is then 0). `a`
 * and `b` need equal total mass (relative 1e-9). The solver rescales the
 * target to `b′ = b × Σa / Σb` and rounds individual masses within 2⁻⁵² Σa
 * of `a` and `b′` before balancing the rounded totals.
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
  const o = options<EmdOptions>(opts, "opts", "emd", ["maxPivots"]);
  const maxPivots = o.maxPivots === undefined ? 0 : u32(o.maxPivots, "maxPivots", 0);
  const n = a.length, m = b.length, l = M.length, len = n + m + l + 3 * (n + m) + 1;
  if (len > scratchLen) {
    scratch = raw.emd_reserve(len, n, m, maxPivots) >>> 3;
    scratchLen = len;
  }
  if (heap.length === 0) heap = new Float64Array(wasmMemory().buffer);
  heap.set(a, scratch);
  heap.set(b, scratch + n);
  heap.set(M, scratch + n + m);
  const k = raw.emd_run(n, m, l, maxPivots);
  if (k < 0) {
    // the solver's own limit is the pivot guard of the options
    const message = raw.emd_error().replace("iteration limit reached", `the pivot limit (maxPivots ${maxPivots || "default, max(1000, 100 · (n + m) · max(n, m))"}) was reached`);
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
  // one allocation instead of four.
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

/** The keys `result` may hold: those of {@link EmdResult}, of which {@link EmdPlan}'s are read. */
const RESULT_KEYS = ["cost", "pivots", "support", "mass", "u", "v", "plan"] as const;

/** An array-like of numbers (a field of the result under test): an array or a typed array, from any realm. */
const arrayLike = (v: unknown): v is ArrayLike<number> => Array.isArray(v) || typedName(v) !== undefined;

/**
 * The values of an array or typed array as a `Float64Array` (a
 * `Float64Array` as it is), with every entry that is not a number (a
 * string, `null`, a hole, a `BigInt`) as `NaN`, so that it fails the
 * certificate's finiteness checks as it did before it was converted.
 */
function numbers(v: ArrayLike<unknown>): Float64Array {
  if (typedName(v) === "Float64Array") return v as Float64Array;
  const out = new Float64Array(v.length);
  for (let i = 0; i < v.length; i++) {
    const x = v[i];
    out[i] = typeof x === "number" ? x : NaN;
  }
  return out;
}

/**
 * Check the LP-duality certificate of an {@link emd} result without
 * running the solver's code.
 *
 * With `b' = b · Σa/Σb`, the plan's marginals `r`, `c`, reduced costs
 * `R_ij = M_ij − u_i − v_j` (evaluated with error-free sums),
 * `S = Σ P_ij |M_ij|`, `G = Σ P_ij |R_ij|` and
 * `V = Σ min(r_i, c_j) · max(0, −R_ij − tol·|M_ij|)`, the certificate holds
 * when the shapes match, `plan`, `u`, `v` and `cost` are finite,
 * `|r_i − a_i| < tol·Σa`, `|c_j − b'_j| < tol·Σa` (for `tol > 0` at least
 * the smallest positive double, so an exact plan passes when `tol·Σa`
 * underflows; `tol = 0` never holds), `P ≥ 0`, `|⟨P, M⟩ − cost| ≤ tol·S` and `G + V ≤ tol·S`, checked in
 * that order; `reason` names the first that fails. Then every plan `Q` with
 * the marginals of `P` has `⟨P, M⟩ ≤ ⟨Q, M⟩ + tol·(S + ⟨Q, |M|⟩)`.
 *
 * The certificate is about the plan it is given. {@link emd} returns a plan
 * with marginals `a` and `b'` up to integer rounding and balancing.
 * Its cost is optimal for that plan's marginals.
 *
 * The problem is checked as by {@link emd}: weights that are not finite and
 * non-negative with a positive finite total, masses that differ by more
 * than a relative 1e-9, an `M` of the wrong length or with a non-finite
 * entry, and a `tol` that is not finite and non-negative throw a
 * `RangeError`. A defect of `result`'s values (an entry that is not finite
 * or not a number, a `cost` that is not a number, a wrong length, a
 * negative plan entry) is a violation, never an exception; only a `result`
 * that is not an object or holds a key an {@link emd} result does not, or a
 * `plan`, `u` or `v` that is not an array or a typed array, is a `TypeError`.
 */
export function emdVerify(a: Vec, b: Vec, M: Vec, result: EmdPlan, opts?: EmdVerifyOptions): EmdVerification {
  need();
  vec(a, "a");
  vec(b, "b");
  vec(M, "M");
  const o = options<EmdVerifyOptions>(opts, "opts", "emdVerify", ["tol"]);
  const tol = o.tol === undefined ? 1e-9 : num(o.tol, "tol");
  // checked before the result's types, as the Rust check does before the weights
  if (!(tol >= 0) || !Number.isFinite(tol)) throw new RangeError(`tol must be finite and non-negative, got ${tol}`);
  if (result === null || typeof result !== "object") throw new TypeError(`result must be an emd result, got ${kind(result)}`);
  known(result, "result", "emdVerify", RESULT_KEYS);
  for (const f of ["plan", "u", "v"] as const)
    if (!arrayLike(result[f])) throw new TypeError(`result.${f} must be an array of numbers, got ${kind(result[f])}`);
  // a cost that is not a number fails where a non-finite one does, and is named as what it is
  const isNumber = typeof result.cost === "number";
  const reason = raw.emd_verify(numbers(a), numbers(b), numbers(M), numbers(result.plan), isNumber ? result.cost : NaN, numbers(result.u), numbers(result.v), tol);
  if (!isNumber && reason === "reported cost NaN is not finite") return { ok: false, reason: `reported cost is not a number, got ${kind(result.cost)}` };
  return { ok: reason === "", reason };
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
  if (X.length === 0) throw new RangeError("x is empty");
  if (Y.length === 0) throw new RangeError("y is empty");
  finite(X, "x");
  finite(Y, "y");
  const o = options<Wasserstein1dOptions>(opts, "opts", "wasserstein1d", ["a", "b", "p"]);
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
  const n = cloud(x, "x", "slicedWasserstein"), m = cloud(y, "y", "slicedWasserstein");
  if (y.d !== x.d) throw new RangeError(`y.d must equal x.d (${x.d}), got ${y.d}`);
  const o = options<SlicedWassersteinOptions>(opts, "opts", "slicedWasserstein", ["projections", "a", "b", "p"]);
  const P = f64(o.projections, "projections");
  if (P.length === 0 || P.length % x.d !== 0) throw new RangeError(`projections must hold a positive whole number of directions of ${x.d} coordinates, got length ${P.length}`);
  finite(x.coords, "x.coords");
  finite(y.coords, "y.coords");
  finite(P, "projections");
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
 * point of the unit disc; d = 3 maps it to the sphere by the disc-to-sphere
 * map ([21](https://topolab.ai/ot/docs/references/#marsaglia-1972)); d ≥ 4
 * normalises standard normals from the polar method ([22](https://topolab.ai/ot/docs/references/#marsaglia-and-bray-1964));
 * d = 1 gives ±1. Disc points are drawn by rejection from pairs of 32-bit
 * outputs of xoshiro128** ([19](https://topolab.ai/ot/docs/references/#blackman-and-vigna-2021))
 * scaled to [−1, 1), seeded by splitmix32 ([20](https://topolab.ai/ot/docs/references/#steele-lea-and-flood-2014)).
 * The logarithm is fdlibm's ([23](https://topolab.ai/ot/docs/references/#sun-microsystems-1993)),
 * not the host's, so a seed gives the same bits wherever it runs.
 * `count · d` must be at most 2³¹ − 1.
 */
export function randomDirections(count: number, d: number, opts?: RandomDirectionsOptions): Float64Array {
  need();
  u32(count, "count", 1);
  u32(d, "d", 1);
  const o = options<RandomDirectionsOptions>(opts, "opts", "randomDirections", ["seed"]);
  const seed = o.seed === undefined ? 1 : num(o.seed, "seed");
  if (!Number.isSafeInteger(seed)) throw new RangeError(`seed must be a safe integer, got ${seed}`);
  if (count * d > 0x7fffffff) throw new RangeError(`count · d must be at most 2147483647, got ${count} · ${d}`);
  const out = new Float64Array(count * d);
  // in pieces of about DIRECTIONS_PIECE values, so wasm memory holds one piece
  const step = Math.max(1, Math.floor(DIRECTIONS_PIECE / d)) * d;
  for (let at = 0; at < out.length; at += step) {
    const len = Math.min(step, out.length - at);
    const address = at === 0 ? raw.directions_first(d, seed, len / d) : raw.directions_next(len / d);
    if (address < 0) throw new RangeError(raw.directions_error());
    // the first piece may have grown the memory
    if (heap.length === 0) heap = new Float64Array(wasmMemory().buffer);
    const p = address / 8;
    out.set(heap.subarray(p, p + len), at);
  }
  return out;
}

/** Values of {@link randomDirections} per call into wasm (256 KiB). */
const DIRECTIONS_PIECE = 1 << 15;

// ---------------------------------------------------------------- barycenters and Gromov–Wasserstein

/** Options of {@link barycenter}. */
export interface BarycenterOptions {
  /** Entropic regularisation ε > 0. Required. */
  reg: number;
  /** Most iterations (an integer ≥ 1). Default 10000. */
  maxIter?: number;
  /** Tolerance on both the histogram change and the coupling residual, finite and ≥ 0. Default 1e-10. */
  tol?: number;
  /** **Experimental**: debiased barycenter ([28](https://topolab.ai/ot/docs/references/#janati-cuturi-and-gramfort-2020)). Default `false` (plain IBP). */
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
 * `weights` (length k, non-negative with a positive total) weight the
 * histograms, normalised to sum 1 (only their ratios matter). Plain IBP is
 * stable; `debiased: true` is experimental (outside the 1e-7 agreement with
 * POT of plain IBP). Check `converged`: an exhausted `maxIter` returns the
 * last iterate.
 */
export function barycenter(hists: Vec, n: number, M: Vec, weights: Vec, opts: BarycenterOptions): BarycenterResult {
  need();
  u32(n, "n", 1);
  const o = options<BarycenterOptions>(opts, "opts", "barycenter", ["reg", "maxIter", "tol", "debiased"]);
  const reg = num(o.reg, "reg");
  const maxIter = o.maxIter === undefined ? 10000 : u32(o.maxIter, "maxIter", 1);
  const tol = o.tol === undefined ? 1e-10 : num(o.tol, "tol");
  const debiased = o.debiased !== undefined && bool(o.debiased, "debiased");
  const H = f64(hists, "hists"), W = f64(weights, "weights");
  if (H.length === 0 || H.length % n !== 0)
    throw new RangeError(`hists must hold whole histograms of n = ${n} bins (a positive multiple of ${n} entries), got length ${H.length}`);
  sized(W.length, H.length / n, "weights", "one weight per histogram");
  // [iterations, converged, change, residual, barycenter (n)]
  const out = raw.barycenter_detailed(H, n, f64(M, "M"), W, reg, maxIter, tol, debiased);
  return { iterations: out[0], converged: out[1] === 1, change: out[2], residual: out[3], barycenter: out.subarray(4) };
}

/** Options of {@link entropicGromovWasserstein}. */
export interface EntropicGromovWassersteinOptions {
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

/** Result of {@link entropicGromovWasserstein}. */
export interface EntropicGromovWassersteinResult {
  /** Gromov–Wasserstein discrepancy [30](https://topolab.ai/ot/docs/references/#peyré-cuturi-and-solomon-2016), the square loss `Σ (C1_ik − C2_jl)² P_ij P_kl` at the returned plan, without a square root or a factor of ½. */
  cost: number;
  /** The coupling (n × m). */
  plan: Float64Array;
  /** Outer iterations. */
  iterations: number;
  /** An f64 outer step met `tol` with a converged inner solve and a feasible plan. */
  converged: boolean;
  /** Frobenius norm of the last outer step; `Infinity` when none ran. */
  change: number;
  /** Largest L¹ error of the plan's row and column marginals. */
  marginalError: number;
}

/**
 * Entropic Gromov–Wasserstein (experimental) between the symmetric structure
 * matrices `C1` (n × n, weights `a`) and `C2` (m × m, weights `b`), in POT's
 * argument order. The plan can depend on the start. Convergence does not
 * guarantee a local minimum. `innerMaxIter` bounds each inner Sinkhorn
 * solve, and an exhausted one keeps `converged` false.
 */
/** Structure matrices C₁ and C₂ carry weights p and q respectively. TS and Python take (C1, C2, a, b) with a = p and b = q. Rust takes (d1, p, d2, q). */
export function entropicGromovWasserstein(C1: Vec, C2: Vec, a: Vec, b: Vec, opts: EntropicGromovWassersteinOptions): EntropicGromovWassersteinResult {
  need();
  const o = options<EntropicGromovWassersteinOptions>(opts, "opts", "entropicGromovWasserstein", ["reg", "maxIter", "tol", "innerMaxIter", "initialPlan"]);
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
  /** The distance; `Infinity` only when the essential parts cannot be matched. */
  distance: number;
  /** Matched pairs as `[i0, j0, i1, j1, …]` (indices of points of `D` and `E`), `-1` for the diagonal. Empty when `distance` is `Infinity`. */
  matching: Int32Array;
}

const unpackMatching = (out: Float64Array): DiagramMatching => ({ distance: out[0], matching: Int32Array.from(out.subarray(1)) });

/** A diagram: `[birth, death, …]`, an even number of entries. */
function diagram(v: Vec, name: string): Float64Array {
  const d = f64(v, name);
  if (d.length % 2 !== 0) throw new RangeError(`${name} must hold (birth, death) pairs, an even number of entries, got length ${d.length}`);
  return d;
}

/**
 * The exact Wasserstein distance of order `order` between two persistence
 * diagrams of one homology dimension, each a flat `[birth, death, …]`
 * array. Essential points (`death = Infinity`) are matched among their own
 * kind by their finite coordinate; differing counts give `Infinity` (as
 * GUDHI and Hera).
 *
 * Distances between points and to the diagonal are computed without
 * overflow or underflow wherever they are representable. The distance is
 * returned only when the powers it is summed from are: a distance to the
 * power `order` that overflows, or a sum of powers below 2⁻⁹⁴⁰ while the
 * diagrams differ, throws a `RangeError` that says so. As
 * `W_q(kD, kE) = k · W_q(D, E)`, scaling the diagrams (down for an
 * overflow, up for an underflow) or a lower `order` brings the powers into
 * range. Dense finite-point costs are limited to 16,777,216 entries
 * (128 MiB, about 4,096 finite points per side); larger requests throw a
 * `RangeError` before allocation that gives the count and the limit (use
 * fewer points, or {@link diagramBottleneck}, which builds no matrix).
 */
export function diagramWasserstein(D: Vec, E: Vec, opts: DiagramWassersteinOptions): DiagramMatching {
  need();
  const o = options<DiagramWassersteinOptions>(opts, "opts", "diagramWasserstein", ["order", "internalP"]);
  const order = num(o.order, "order");
  const internalP = o.internalP === undefined ? Infinity : num(o.internalP, "internalP");
  return unpackMatching(raw.persistence_wasserstein(diagram(D, "D"), diagram(E, "E"), order, internalP));
}

/**
 * The exact bottleneck distance (L∞ ground metric) between two persistence
 * diagrams of one homology dimension, with an optimal matching. Essential
 * points are matched as by {@link diagramWasserstein}, and differing counts
 * give `Infinity`. Distances between finite points and to the diagonal
 * never overflow; a finite distance that a double cannot hold (matched
 * essential points about `1e308` apart) throws a `RangeError`, as
 * {@link diagramWasserstein} does.
 */
export function diagramBottleneck(D: Vec, E: Vec): DiagramMatching {
  need();
  return unpackMatching(raw.persistence_bottleneck(diagram(D, "D"), diagram(E, "E")));
}

// ---------------------------------------------------------------- WebGPU

export { GpuSinkhorn } from "../gpu/sinkhorn.js";
export type { GpuSinkhornOptions, GpuSinkhornProblem, GpuSinkhornResult } from "../gpu/sinkhorn.js";

export type { CapacityError, CapacityDetails } from './memory.js';
