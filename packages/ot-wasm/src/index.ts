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
  const r = raw.sinkhorn_solve(f64(a), f64(b), f64(cost), opts.reg, opts.maxIter ?? 10000, opts.tol ?? 1e-9, opts.epsilonScaling ?? 0.5, opts.method === "dense" ? 1 : 0);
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

/** W_p^p between weighted point sets on the line. */
export function wasserstein1d(x: Vec, y: Vec, a: Vec, b: Vec, p = 2): number {
  return raw.wasserstein_1d_solve(f64(x), f64(y), f64(a), f64(b), p);
}

/** Sliced Wasserstein with caller-supplied unit directions (`l × d`, row-major). */
export function slicedWasserstein(x: Vec, y: Vec, d: number, a: Vec, b: Vec, projections: Vec, p = 2): number {
  return raw.sliced_wasserstein_solve(f64(x), f64(y), d, f64(a), f64(b), f64(projections), p);
}

/** Deterministic unit directions on S^{d−1} from a seeded xorshift; use for reproducible sliced distances. */
export function randomDirections(l: number, d: number, seed = 1): Float64Array {
  let s = BigInt(seed) || 1n;
  const next = () => {
    s ^= s << 13n; s &= 0xffffffffffffffffn;
    s ^= s >> 7n;
    s ^= s << 17n; s &= 0xffffffffffffffffn;
    return Number(s >> 11n) / 2 ** 53;
  };
  const out = new Float64Array(l * d);
  for (let k = 0; k < l; k++) {
    let norm = 0;
    for (let c = 0; c < d; c++) {
      // Box–Muller
      const u1 = Math.max(next(), 1e-300);
      const u2 = next();
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      out[k * d + c] = z;
      norm += z * z;
    }
    norm = Math.sqrt(norm) || 1;
    for (let c = 0; c < d; c++) out[k * d + c] /= norm;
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

export { GpuSinkhorn } from "../gpu/sinkhorn.js";
export type { GpuSinkhornOptions, GpuSinkhornProblem, GpuSinkhornResult } from "../gpu/sinkhorn.js";
