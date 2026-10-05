/**
 * ot-wasm public API. Thin, typed wrapper over the wasm-bindgen exports in
 * `pkg/` (CPU, f64). The WebGPU path lives in `ot-wasm/gpu`.
 *
 * All matrices are row-major flat arrays. Weights need not sum to one for
 * the 1-D/sliced functions; balanced solvers require equal total mass.
 */
import init, * as raw from "../pkg/ot_wasm.js";

export type Vec = Float64Array | number[];

let ready: Promise<void> | null = null;
/** The module's linear memory, kept by `initOt`. */
let memory: WebAssembly.Memory | undefined;

/** Initialise the wasm module once. Pass a `WebAssembly.Module`/bytes/URL to override the default locator. */
export function initOt(moduleOrPath?: Parameters<typeof init>[0]): Promise<void> {
  if (!ready)
    ready = init(moduleOrPath === undefined ? undefined : moduleOrPath).then((w) => {
      memory = w.memory;
    });
  return ready;
}

/** The linear memory; a module initialised through `pkg/ot_wasm.js` itself is found through `initSync`, which returns it. */
const wasmMemory = (): WebAssembly.Memory => (memory ??= raw.initSync({ module: undefined as never }).memory);

/** Version of the compiled core. */
export function version(): string {
  return raw.version();
}

export type MetricName = "sqeuclidean" | "euclidean" | "minkowski";

const metricCode = (m: MetricName): number => (m === "euclidean" ? 1 : m === "minkowski" ? 2 : 0);

const f64 = (v: Vec): Float64Array => (v instanceof Float64Array ? v : Float64Array.from(v));

/** Dense n×m cost matrix between two point clouds of dimension `d`. */
export function pairwiseCost(x: Vec, y: Vec, d: number, metric: MetricName = "sqeuclidean", p = 2): Float64Array {
  return raw.pairwise_cost(f64(x), f64(y), d, metricCode(metric), p);
}

export interface SinkhornOptions {
  /** Entropic regularisation ε > 0 (cost units). */
  reg: number;
  /** Max sweeps at the final ε. Default 10000. */
  maxIter?: number;
  /** L¹ marginal tolerance. Default 1e-9. */
  tol?: number;
  /** ε-scaling ratio in (0,1); 0 disables. Default 0.5. */
  epsilonScaling?: number;
  /** "log" (stable, default) or "dense" (multiplicative; falls back to log on underflow). */
  method?: "log" | "dense";
  /** "log" only: over-relaxed sweeps (default `true`; same fixed point, fewer sweeps). `false` runs plain sweeps. */
  overrelaxation?: boolean;
}

export interface SinkhornResult {
  f: Float64Array;
  g: Float64Array;
  transportCost: number;
  dualValue: number;
  marginalError: number;
  iterations: number;
  converged: boolean;
}

/** Entropic OT between histograms `a`, `b` for cost `C` (n×m). */
export function sinkhorn(a: Vec, b: Vec, cost: Vec, opts: SinkhornOptions): SinkhornResult {
  const method = opts.method === "dense" ? 1 : opts.overrelaxation === false ? 2 : 0;
  // [transportCost, dualValue, marginalError, iterations, converged, f (n), g (m)]
  const r = raw.sinkhorn_solve(f64(a), f64(b), f64(cost), opts.reg, opts.maxIter ?? 10000, opts.tol ?? 1e-9, opts.epsilonScaling ?? 0.5, method);
  const n = a.length;
  return { f: r.subarray(5, 5 + n), g: r.subarray(5 + n), transportCost: r[0], dualValue: r[1], marginalError: r[2], iterations: r[3], converged: r[4] === 1 };
}

/** Dense entropic plan from potentials. */
export function sinkhornPlan(a: Vec, b: Vec, cost: Vec, f: Vec, g: Vec, reg: number): Float64Array {
  return raw.sinkhorn_plan(f64(a), f64(b), f64(cost), f64(f), f64(g), reg);
}

/** Sinkhorn divergence S_ε(α, β) = OT_ε(α,β) − ½OT_ε(α,α) − ½OT_ε(β,β) (transport-cost form). */
export function sinkhornDivergence(a: Vec, b: Vec, cXY: Vec, cXX: Vec, cYY: Vec, opts: SinkhornOptions): { divergence: number; otXY: number; otXX: number; otYY: number } {
  const [divergence, otXY, otXX, otYY] = raw.sinkhorn_divergence_solve(f64(a), f64(b), f64(cXY), f64(cXX), f64(cYY), opts.reg, opts.maxIter ?? 10000, opts.tol ?? 1e-9, opts.epsilonScaling ?? 0.5);
  return { divergence, otXY, otXX, otYY };
}

/** An exact solution: the plan as its non-zero entries, its cost and the dual potentials. */
export interface EmdResult {
  /** Optimal cost `⟨P, C⟩`. */
  readonly cost: number;
  /** Network simplex pivots (0 when the assignment search solved the problem). */
  readonly pivots: number;
  /** Flat indices `i·m + j` of the plan's non-zero entries, increasing; at most `n + m − 1` of them. */
  readonly support: Uint32Array;
  /** The plan's entries at `support`. */
  readonly mass: Float64Array;
  /** Dual potential on sources (length n). */
  readonly u: Float64Array;
  /** Dual potential on targets (length m). */
  readonly v: Float64Array;
  /** The dense `n × m` plan, built from `support` and `mass` on first access. */
  readonly plan: Float64Array;
}

/**
 * The result of one `emd` call: one copy of the output out of wasm memory (`[cost, pivots, k, support (k), mass (k),
 * u (n), v (m)]`); the arrays are views of it or built from it on first access, so a caller that reads the cost
 * pays for no array it does not use. A short output is copied into a plain array: up to about 256 values, V8 copies
 * them faster than it allocates a typed array (Node 24: 89 against 254 ns for 64 values, 361 against 360 ns for 256).
 */
class EmdSolution implements EmdResult {
  readonly cost: number;
  readonly pivots: number;
  readonly #out: Float64Array | number[];
  readonly #n: number;
  readonly #m: number;
  #support?: Uint32Array;
  #mass?: Float64Array;
  #u?: Float64Array;
  #v?: Float64Array;
  #plan?: Float64Array;

  constructor(out: Float64Array | number[], n: number, m: number) {
    this.cost = out[0];
    this.pivots = out[1];
    this.#out = out;
    this.#n = n;
    this.#m = m;
  }

  get support(): Uint32Array {
    if (this.#support === undefined) {
      const k = this.#out[2], s = new Uint32Array(k);
      for (let t = 0; t < k; t++) s[t] = this.#out[3 + t];
      this.#support = s;
    }
    return this.#support;
  }

  get mass(): Float64Array {
    const k = this.#out[2];
    return (this.#mass ??= this.#part(3 + k, k));
  }

  get u(): Float64Array {
    return (this.#u ??= this.#part(3 + 2 * this.#out[2], this.#n));
  }

  get v(): Float64Array {
    return (this.#v ??= this.#part(3 + 2 * this.#out[2] + this.#n, this.#m));
  }

  /** `len` values of the output from `start`: a view of a typed output, a copy of a plain one. */
  #part(start: number, len: number): Float64Array {
    const out = this.#out;
    if (out instanceof Float64Array) return out.subarray(start, start + len);
    const p = new Float64Array(len);
    for (let t = 0; t < len; t++) p[t] = out[start + t];
    return p;
  }

  get plan(): Float64Array {
    if (this.#plan === undefined) {
      const p = new Float64Array(this.#n * this.#m), support = this.support, mass = this.mass;
      for (let t = 0; t < support.length; t++) p[support[t]] = mass[t];
      this.#plan = p;
    }
    return this.#plan;
  }
}

/**
 * emd's scratch region in wasm memory: start (index of an f64) and length, reserved by `emd_reserve` and reused by
 * every call, and the view of the memory it is written and read through. Memory growth detaches the view's buffer
 * (its length drops to 0), and the view is then built again.
 */
let scratch = 0, scratchLen = 0, heap = new Float64Array(0);
/** Scratch regions longer than this (f64 values, 512 KiB) are released after the call rather than kept. */
const KEEP = 1 << 16;
/** Outputs of at most this many values are copied into a plain array (see `EmdSolution`). */
const SHORT = 192;

/**
 * Exact OT (transportation LP) by network simplex, at any cost scale (see `ot_core::emd`); square problems up to
 * n = 512 with equal masses are first solved as assignments (Jonker–Volgenant shortest augmenting paths) and returned
 * with an exact certificate of optimality (`pivots` is then 0). The plan's marginals are the given masses when every
 * mass is a whole multiple of the smallest positive one (uniform masses), else within 2⁻⁵² Σa of them. `maxPivots`
 * (0 = automatic) only guards against a defect.
 *
 * One call writes `a`, `b` and `cost` into a scratch region of wasm memory that the module keeps (no allocation once
 * it has the size), runs the solver there, and copies the output out once; the result's arrays are views of that
 * copy or built from it when first read (`plan`, the dense `n × m` plan, included).
 */
export function emd(a: Vec, b: Vec, cost: Vec, maxPivots = 0): EmdResult {
  const n = a.length, m = b.length, l = cost.length, len = n + m + l + 3 * (n + m) + 1;
  if (len > scratchLen) {
    scratch = raw.emd_reserve(len) >>> 3;
    scratchLen = len;
  }
  if (heap.length === 0) heap = new Float64Array(wasmMemory().buffer);
  heap.set(a, scratch);
  heap.set(b, scratch + n);
  heap.set(cost, scratch + n + m);
  const k = raw.emd_run(n, m, l, maxPivots);
  if (k < 0) throw new Error(raw.emd_error());
  // the solve may have grown the memory
  if (heap.length === 0) heap = new Float64Array(wasmMemory().buffer);
  const o = scratch + n + m + l, size = 3 + 2 * k + n + m;
  let out: Float64Array | number[];
  if (size <= SHORT) {
    out = new Array<number>(size);
    for (let t = 0; t < size; t++) out[t] = heap[o + t];
  } else out = new Float64Array(heap.subarray(o, o + size));
  if (scratchLen > KEEP) {
    raw.emd_reserve(0);
    scratchLen = 0;
  }
  return new EmdSolution(out, n, m);
}

/**
 * LP-duality certificate for an `emd` result: empty string when it holds, else the first violated condition.
 * Same rule as `ot_core::emd::verify`, restated in TypeScript so the check does not run the solver's code. With
 * `b' = b · Σa/Σb`, the plan's marginals `r`, `c`, reduced costs `R_ij = C_ij − u_i − v_j` (evaluated with
 * error-free sums), `S = Σ P_ij |C_ij|`, `G = Σ P_ij |R_ij|` and `V = Σ min(r_i, c_j) · max(0, −R_ij − tol·|C_ij|)`,
 * it requires: shapes match and `C`, `u`, `v` finite; `|r_i − a_i| < tol`, `|c_j − b'_j| < tol`; `P ≥ 0`;
 * `|⟨P, C⟩ − cost| ≤ tol·S`; `G + V ≤ tol·S`. Then every plan `Q` with the marginals of `P` has
 * `⟨P, C⟩ ≤ ⟨Q, C⟩ + tol·(S + ⟨Q, |C|⟩)`. Until 2026-10-05 the cost and duality tolerances were
 * `tol · max(1, max |C|)`, which one far pair made useless.
 */
export function emdVerify(a: Vec, b: Vec, cost: Vec, r: EmdPlan, tol = 1e-9): string {
  return verifyImpl(a, b, cost, r, tol);
}

/** What `emdVerify` reads: a dense plan, its reported cost and the potentials (an `EmdResult`, or one built by hand). */
export interface EmdPlan {
  readonly plan: ArrayLike<number>;
  readonly cost: number;
  readonly u: ArrayLike<number>;
  readonly v: ArrayLike<number>;
}

function verifyImpl(a: Vec, b: Vec, cost: Vec, r: EmdPlan, tol: number): string {
  // Pure TypeScript re-statement of ot_core::emd::verify so the certificate
  // does not depend on the solver's own code path.
  const n = a.length, m = b.length;
  if (r.plan.length !== n * m || r.u.length !== n || r.v.length !== m || cost.length !== n * m) return "shape mismatch";
  for (let e = 0; e < n * m; e++) if (!Number.isFinite(cost[e])) return "non-finite cost or potential";
  for (let i = 0; i < n; i++) if (!Number.isFinite(r.u[i])) return "non-finite cost or potential";
  for (let j = 0; j < m; j++) if (!Number.isFinite(r.v[j])) return "non-finite cost or potential";
  let sa = 0, sb = 0;
  for (let i = 0; i < n; i++) sa += a[i];
  for (let j = 0; j < m; j++) sb += b[j];
  const scale = sa / sb;
  const rows = new Float64Array(n), cols = new Float64Array(m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { rows[i] += r.plan[i * m + j]; cols[j] += r.plan[i * m + j]; }
  for (let i = 0; i < n; i++) if (!(Math.abs(rows[i] - a[i]) < tol)) return `row marginal ${i}: ${rows[i]} vs ${a[i]}`;
  for (let j = 0; j < m; j++) {
    const target = b[j] * scale;
    if (!(Math.abs(cols[j] - target) < tol)) return `column marginal ${j}: ${cols[j]} vs ${target}`;
  }
  let primal = 0, s = 0, g = 0, viol = 0, worst = 0, wi = 0, wj = 0, wrc = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    const p = r.plan[i * m + j], c = cost[i * m + j];
    if (!(p >= 0)) return `negative plan entry at (${i},${j})`;
    // C − u − v as s2 + (e1 + e2) from two error-free sums (TwoSum)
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
  if (!(Math.abs(primal - r.cost) <= tol * s)) return `reported cost ${r.cost} differs from <P,C> = ${primal}`;
  if (!(g + viol <= tol * s)) {
    const sums = `slackness ${g.toExponential()} + violations ${viol.toExponential()} > tol·S = ${(tol * s).toExponential()}`;
    return viol > g ? `dual infeasible at (${wi},${wj}): C − u − v = ${wrc.toExponential()}; ${sums}` : `duality gap: ${sums}`;
  }
  return "";
}

/** W_p^p between weighted point sets on the line. */
export function wasserstein1d(x: Vec, y: Vec, a: Vec, b: Vec, p = 2): number {
  return raw.wasserstein_1d_solve(f64(x), f64(y), f64(a), f64(b), p);
}

/** Sliced Wasserstein with caller-supplied unit directions (`l × d`, row-major). */
export function slicedWasserstein(x: Vec, y: Vec, d: number, a: Vec, b: Vec, projections: Vec, p = 2): number {
  return raw.sliced_wasserstein_solve(f64(x), f64(y), d, f64(a), f64(b), f64(projections), p);
}

/**
 * Deterministic unit directions on S^{d−1} (`l × d`, row-major); use for reproducible sliced distances.
 * Uniform on the sphere: d = 2 normalises a uniform point of the unit disc; d = 3 maps it to the sphere by
 * Marsaglia's method (Marsaglia 1972, Ann. Math. Stat. 43(2):645); d ≥ 4 normalises standard normals from the
 * polar method (Marsaglia & Bray 1964); d = 1 gives ±1. Disc points are drawn by rejection from pairs of 32-bit
 * outputs of xoshiro128** (Blackman & Vigna 2021, ACM TOMS 47(4):36) scaled to [−1, 1), seeded by splitmix32
 * with `seed` taken modulo 2³². The stream for a given seed differs from 0.1.0's (a BigInt xorshift64 with
 * Box–Muller). The generator state lives in locals and its step is written out where it is used: captured by
 * a closure it would live on the heap, which measured 3× slower.
 */
export function randomDirections(l: number, d: number, seed = 1): Float64Array {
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
  const out = new Float64Array(l * d);
  let x = 0, y = 0, q = 0, t = 0, r = 0;
  if (d <= 3) {
    for (let k = 0; k < l; k++) {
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
  for (let k = 0; k < l; k++) {
    const o = k * d;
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
      out[o + c] = z;
      n2 += z * z;
    }
    const w = 1 / Math.sqrt(n2);
    for (let c = 0; c < d; c++) out[o + c] *= w;
  }
  return out;
}

export interface UnbalancedResult {
  f: Float64Array;
  g: Float64Array;
  transportCost: number;
  mass: number;
  iterations: number;
  converged: boolean;
}

/** KL-unbalanced entropic OT with reach `regM`. */
export function sinkhornUnbalanced(a: Vec, b: Vec, cost: Vec, opts: SinkhornOptions & { regM: number }): UnbalancedResult {
  const out = raw.unbalanced_solve(f64(a), f64(b), f64(cost), opts.reg, opts.regM, opts.maxIter ?? 10000, opts.tol ?? 1e-10, opts.epsilonScaling ?? 0.5);
  const n = a.length;
  return { transportCost: out[0], mass: out[1], iterations: out[2], converged: out[3] === 1, f: out.slice(4, 4 + n), g: out.slice(4 + n) };
}

/** Fixed-support entropic barycenter of `k` histograms (`hists` is k×n).
 *  Plain IBP (`debiased` omitted/false) is stable. `debiased: true` (Janati et al. 2020) is **experimental** and not under the 1e-7 POT claim. */
export function barycenter(hists: Vec, n: number, cost: Vec, weights: Vec, opts: { reg: number; maxIter?: number; tol?: number; /** Experimental. */ debiased?: boolean }): Float64Array {
  return raw.barycenter_solve(f64(hists), n, f64(cost), f64(weights), opts.reg, opts.maxIter ?? 10000, opts.tol ?? 1e-10, opts.debiased ?? false);
}

/** Entropic Gromov–Wasserstein (experimental). */
export function gromovWasserstein(d1: Vec, p: Vec, d2: Vec, q: Vec, opts: { reg: number; maxIter?: number; tol?: number }): { gwDist: number; iterations: number; converged: boolean; plan: Float64Array } {
  const out = raw.gromov_solve(f64(d1), f64(p), f64(d2), f64(q), opts.reg, opts.maxIter ?? 1000, opts.tol ?? 1e-9);
  return { gwDist: out[0], iterations: out[1], converged: out[2] === 1, plan: out.slice(3) };
}

export interface DiagramMatching {
  /** The distance; `Infinity` when the essential parts cannot be matched. */
  distance: number;
  /** Matched pairs as `[i0, j0, i1, j1, ...]` (indices into the two diagrams), `-1` for the diagonal. Empty when `distance` is `Infinity`. */
  matching: Int32Array;
}

const unpackMatching = (out: Float64Array): DiagramMatching => ({ distance: out[0], matching: Int32Array.from(out.subarray(1)) });

/**
 * Exact Wasserstein distance `W_q` between two persistence diagrams, flat `[birth, death, ...]`.
 * Essential points (`death = Infinity`, `birth = -Infinity`) are matched among their own kind by
 * their finite coordinate; differing counts give `Infinity` (GUDHI/Hera convention).
 * Defaults follow GUDHI: `order` 1, ground metric `internalP` = `Infinity` (L∞).
 */
export function diagramWasserstein(dgm1: Vec, dgm2: Vec, opts: { order?: number; internalP?: number } = {}): DiagramMatching {
  return unpackMatching(raw.persistence_wasserstein(f64(dgm1), f64(dgm2), opts.order ?? 1, opts.internalP ?? Infinity));
}

/** Exact bottleneck distance between two persistence diagrams (L∞ ground metric), with an optimal matching. */
export function diagramBottleneck(dgm1: Vec, dgm2: Vec): DiagramMatching {
  return unpackMatching(raw.persistence_bottleneck(f64(dgm1), f64(dgm2)));
}

export { GpuSinkhorn } from "../gpu/sinkhorn.js";
/** Experimental f32 WebGPU matrix product (see gpu/matmul.ts); not used by the CPU solvers. */
export { GpuMatmul } from "../gpu/matmul.js";
export type { GpuSinkhornOptions, GpuSinkhornProblem, GpuSinkhornResult } from "../gpu/sinkhorn.js";
