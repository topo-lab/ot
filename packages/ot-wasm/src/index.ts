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

/** Initialise the wasm module once. Pass a `WebAssembly.Module`/bytes/URL to override the default locator. */
export function initOt(moduleOrPath?: Parameters<typeof init>[0]): Promise<void> {
  if (!ready) ready = init(moduleOrPath === undefined ? undefined : moduleOrPath).then(() => undefined);
  return ready;
}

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
  const r = raw.sinkhorn_solve(f64(a), f64(b), f64(cost), opts.reg, opts.maxIter ?? 10000, opts.tol ?? 1e-9, opts.epsilonScaling ?? 0.5, method);
  try {
    return { f: r.f, g: r.g, transportCost: r.transportCost, dualValue: r.dualValue, marginalError: r.marginalError, iterations: r.iterations, converged: r.converged };
  } finally {
    r.free();
  }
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

export interface EmdResult {
  plan: Float64Array;
  cost: number;
  u: Float64Array;
  v: Float64Array;
  pivots: number;
}

/** Exact OT (transportation LP) by network simplex. */
export function emd(a: Vec, b: Vec, cost: Vec, maxPivots = 0): EmdResult {
  const r = raw.emd_solve(f64(a), f64(b), f64(cost), maxPivots);
  try {
    return { plan: r.plan, cost: r.cost, u: r.u, v: r.v, pivots: r.pivots };
  } finally {
    r.free();
  }
}

/** LP-duality certificate for an `emd` result: empty string when optimal, else the violated condition. */
export function emdVerify(a: Vec, b: Vec, cost: Vec, r: EmdResult, tol = 1e-9): string {
  return verifyImpl(a, b, cost, r, tol);
}

function verifyImpl(a: Vec, b: Vec, cost: Vec, r: EmdResult, tol: number): string {
  // Pure TypeScript re-statement of ot_core::emd::verify so the certificate
  // does not depend on the solver's own code path.
  const n = a.length, m = b.length;
  if (r.plan.length !== n * m || r.u.length !== n || r.v.length !== m || cost.length !== n * m) return "shape mismatch";
  let sa = 0, sb = 0;
  for (let i = 0; i < n; i++) sa += a[i];
  for (let j = 0; j < m; j++) sb += b[j];
  const scale = sa / sb;
  let cmax = 1;
  for (let e = 0; e < n * m; e++) cmax = Math.max(cmax, Math.abs(cost[e]));
  for (let i = 0; i < n; i++) { let rs = 0; for (let j = 0; j < m; j++) rs += r.plan[i * m + j]; if (Math.abs(rs - a[i]) >= tol) return `row marginal ${i}: ${rs} vs ${a[i]}`; }
  for (let j = 0; j < m; j++) { let cs = 0; for (let i = 0; i < n; i++) cs += r.plan[i * m + j]; if (Math.abs(cs - b[j] * scale) >= tol) return `column marginal ${j}: ${cs} vs ${b[j] * scale}`; }
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    if (r.plan[i * m + j] < 0) return `negative plan entry at (${i},${j})`;
    if (r.u[i] + r.v[j] > cost[i * m + j] + tol * cmax) return `dual infeasible at (${i},${j})`;
  }
  let primal = 0;
  for (let e = 0; e < n * m; e++) primal += r.plan[e] * cost[e];
  if (Math.abs(primal - r.cost) >= tol * cmax) return `reported cost ${r.cost} differs from <P,C> = ${primal}`;
  let dual = 0;
  for (let i = 0; i < n; i++) dual += a[i] * r.u[i];
  for (let j = 0; j < m; j++) dual += b[j] * scale * r.v[j];
  if (Math.abs(dual - primal) >= tol * cmax) return `duality gap: dual=${dual} primal=${primal}`;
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
