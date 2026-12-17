/**
 * WebGPU log-domain Sinkhorn with on-the-fly squared-Euclidean cost.
 *
 * Each half-step runs the `softmin` kernel of sinkhorn.wgsl: 64 threads per
 * output row and a workgroup-memory reduction (no subgroups needed). ε
 * levels above the target run `levelSweeps` sweeps each (default 5) as warm
 * starts; the target level is checked every `checkEvery` sweeps.
 *
 * The CPU solver (`sinkhorn`, f64) is the reference. This runs in f32; the
 * usable floor is roughly ε / max|C| ≥ 1e-4. Points must have d ≤ 4. The
 * unbalanced penalty `regM` is the marginal penalty ρ ([24](https://topolab.ai/ot/docs/references/#chizat-et-al-2018))
 * (POT's `reg_m`): each update is damped by ρ / (ρ + ε).
 *
 * Input that f32 cannot hold is rejected before any GPU allocation: a
 * coordinate that is not finite as f32 (|v| > 3.4e38 included), a squared
 * point-cloud diameter above f32 max or whose ratio to `reg` is, a `reg`
 * that is not a normal positive f32, an ε-scaling schedule longer than 1024
 * levels, and buffers above the device's limits; so are integer controls
 * that are not u32 integers and, for balanced OT, unequal masses. The
 * weights are copied when `solve` is called. Every buffer a solve creates
 * is destroyed on every exit path.
 */
import { SINKHORN_WGSL } from "./sinkhorn_wgsl.js";
import { cloud, kind, known, num, options, sized, typedName, u32 } from "../src/check.js";
import type { PointCloud } from "../src/check.js";

// The declarations name GPUDevice. A program without @webgpu/types (a Node app,
// or a browser app that does not use WebGPU) could not compile them with
// skipLibCheck off; this empty interface gives the name a meaning there and
// merges with @webgpu/types' GPUDevice where that is present.
declare global {
  interface GPUDevice {}
}

/** The problem {@link GpuSinkhorn.solve} solves: two point clouds of the same dimension d ≤ 4 and their weights (no other keys). */
export interface GpuSinkhornProblem {
  /** Source points (n points, `x.d` from 1 to 4). */
  x: PointCloud;
  /** Target points (m points, `y.d === x.d`). */
  y: PointCloud;
  /** Source weights (length n). */
  a: Float32Array | Float64Array | number[];
  /** Target weights (length m). */
  b: Float32Array | Float64Array | number[];
}

/** Options of {@link GpuSinkhorn.solve}. */
export interface GpuSinkhornOptions {
  /** Entropic regularisation ε (in units of squared distance), a normal positive f32. Required. */
  reg: number;
  /** Most sweeps at the final ε (an integer ≥ 0). Default 1000. */
  maxIter?: number;
  /**
   * Balanced: stop when the marginal error ‖P1 − a‖₁ (see {@link GpuSinkhornResult.stoppingResidual}) is at most
   * `tol`. Unbalanced: stop when max|Δf|/ε ≤ tol. Finite, ≥ 0. Default 1e-4 (f32).
   */
  tol?: number;
  /** ε-scaling ratio in (0, 1), or 0 for none. Default 0.5. */
  epsilonScaling?: number;
  /** Check convergence every k sweeps (each check is a GPU readback; an integer ≥ 1). Default 10. */
  checkEvery?: number;
  /** Sweeps per ε level above the target (warm starts only; the target level runs to `tol`; an integer ≥ 1). Default 5. */
  levelSweeps?: number;
  /**
   * KL penalty ρ > 0 on each marginal, as `regM` of `sinkhornUnbalanced`; `Infinity` (default) is balanced OT,
   * which needs equal masses: within a relative 1e-9, as on the CPU, plus the f32 rounding of the weights given
   * as a `Float32Array`, 2⁻²⁴ of that side's total (so uniform `Float32Array` weights of different lengths pass).
   */
  regM?: number;
  /** Over-relaxation ω ∈ [1, 2). Default 1. */
  omega?: number;
}

/** Result of {@link GpuSinkhorn.solve}. */
export interface GpuSinkhornResult {
  /** Dual potential on the sources (length n), f32. */
  f: Float32Array;
  /** Dual potential on the targets (length m), f32. */
  g: Float32Array;
  /** Transport cost `⟨P, C⟩` of the plan, for the squared Euclidean cost (no entropy term). */
  transportCost: number;
  /** Total mass of the plan. */
  mass: number;
  /**
   * Balanced mode reports the last checked row L¹ error ‖P1 − a‖₁ before the extra row update (f32, clamped exponential).
   * With `omega = 1`, that plan has columns `b`. The returned potentials give rows `a` and columns
   * within `stoppingResidual` of `b`, up to f32 rounding. With `omega > 1`, the last update is
   * over-relaxed and neither marginal is guaranteed exact. Use `sinkhornPlan` to check both.
   * Unbalanced: maxᵢ |Δfᵢ|/ε before overrelaxation. `Infinity` when no check ran.
   */
  stoppingResidual: number;
  /** Total sweeps over all ε levels (as on the CPU). */
  iterations: number;
  /**
   * Whether the residual met `tol` within `maxIter` and, for balanced OT, the plan's `mass` is within `tol` of
   * the total of `a`. With `maxIter: 0`, balanced OT checks the starting plan, as `sinkhorn` does; unbalanced OT
   * runs no sweep and reports `false`, as `sinkhornUnbalanced` does.
   */
  converged: boolean;
  /** Wall time in ms (includes readbacks). */
  timeMs: number;
}

const WG = 256;
/** Threads per output row in the `softmin` kernel (its `RT` override). */
const ROW_THREADS = 64;
/** WebGPU's guaranteed `maxComputeWorkgroupsPerDimension`. */
const MAX_GROUPS = 65535;
/** Largest finite f32. Squared distances and ε live in f32 on the GPU. */
const F32_MAX = 3.4028234663852886e38;
/** Smallest normal f32: GPUs flush subnormals, so ε below this is 0 on the device. */
const F32_MIN_NORMAL = 1.1754943508222875e-38;
/** Most ε levels, the target included (as `kernel::MAX_LEVELS` on the CPU): more is a configuration error, not a long run. */
const MAX_EPS_LEVELS = 1024;

/** Everything `solve` derives from its arguments without touching the GPU. */
interface PreparedSolve {
  n: number;
  m: number;
  d: number;
  xs: Float32Array;
  ys: Float32Array;
  logA: Float32Array;
  logB: Float32Array;
  /** The source weights as copied at the call, and their total. */
  a: Float64Array;
  massA: number;
  schedule: number[];
  reg: number;
  maxIter: number;
  tol: number;
  checkEvery: number;
  levelSweeps: number;
  regM: number;
  omega: number;
}

/**
 * Weights of the GPU solver, copied (a later change to the caller's array
 * does not reach a solve in progress): a `Float32Array`, a `Float64Array`
 * or an array of numbers. `f32` tells whether they came as a `Float32Array`.
 */
const weights = (v: unknown, name: string): { w: Float64Array; f32: boolean } => {
  const t = typedName(v);
  if (t === "Float64Array" || t === "Float32Array") return { w: Float64Array.from(v as ArrayLike<number>), f32: t === "Float32Array" };
  if (Array.isArray(v)) {
    const w = new Float64Array(v.length);
    for (let i = 0; i < v.length; i++) {
      const x: unknown = v[i];
      if (typeof x !== "number") throw new TypeError(`${name}[${i}] must be a number, got ${i in v ? kind(x) : "a hole"}`);
      w[i] = x;
    }
    return { w, f32: false };
  }
  throw new TypeError(`${name} must be a Float32Array, a Float64Array or an array of numbers, got ${kind(v)}`);
};

/** The keys of a {@link GpuSinkhornProblem}. */
const PROBLEM_KEYS = ["x", "y", "a", "b"] as const;
/** The option keys of {@link GpuSinkhorn.solve}. */
const SOLVE_KEYS = ["reg", "maxIter", "tol", "epsilonScaling", "checkEvery", "levelSweeps", "regM", "omega"] as const;
/** Unit roundoff of f32. */
const F32_EPS = 2 ** -24;

/**
 * Entropic OT between two point clouds on WebGPU, f32, with the squared
 * Euclidean cost computed on the fly (no n × m matrix). It keeps no buffer
 * between solves, so it needs no `dispose`.
 */
export class GpuSinkhorn {
  private constructor(
    readonly device: GPUDevice,
    private readonly softmin: GPUComputePipeline,
    private readonly rowCost: GPUComputePipeline,
    private readonly layout: GPUBindGroupLayout,
  ) {}

  /** True if `navigator.gpu` exists (does not guarantee an adapter). */
  static get available(): boolean {
    return typeof navigator !== "undefined" && !!(navigator as unknown as { gpu?: unknown }).gpu;
  }

  /** Compile the kernels on `device` (by default a new device from the default adapter). */
  static async create(device?: GPUDevice): Promise<GpuSinkhorn> {
    if (device !== undefined && typeof (device as { createShaderModule?: unknown } | null)?.createShaderModule !== "function")
      throw new TypeError(`GpuSinkhorn.create: device must be a GPUDevice, got ${kind(device)}`);
    if (!device) {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw new Error("WebGPU adapter not available");
      device = await adapter.requestDevice();
    }
    const module = device.createShaderModule({ code: SINKHORN_WGSL, label: "topolab OT sinkhorn" });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error("WGSL compile error: " + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; "));
    const st = (i: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({
      binding: i,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type },
    });
    const layout = device.createBindGroupLayout({
      entries: [
        st(0, "uniform"),
        st(1, "read-only-storage"),
        st(2, "read-only-storage"),
        st(3, "read-only-storage"),
        st(4, "read-only-storage"),
        st(5, "storage"),
        st(6, "storage"),
        st(7, "read-only-storage"),
      ],
    });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const softmin = await device.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: "softmin", constants: { RT: ROW_THREADS } } });
    const rowCost = await device.createComputePipelineAsync({ layout: pl, compute: { module, entryPoint: "row_cost" } });
    return new GpuSinkhorn(device, softmin, rowCost, layout);
  }

  /**
   * Solve one problem. Input the f32 kernels cannot represent is rejected
   * before any GPU allocation, and every buffer the solve creates is
   * destroyed on every exit path.
   */
  async solve(problem: GpuSinkhornProblem, opts: GpuSinkhornOptions): Promise<GpuSinkhornResult> {
    const t0 = performance.now();
    // All validation and derivation happens before the first GPU allocation, so
    // a rejected problem costs nothing on the device.
    const prepared = this.prepare(problem, opts);
    // Every buffer `execute` creates is registered here and destroyed on every
    // exit path, including a rejected mapAsync or a lost device.
    const owned: GPUBuffer[] = [];
    try {
      return await this.execute(prepared, owned, t0);
    } finally {
      for (const b of owned) b.destroy();
    }
  }

  /** Validate the problem and derive host-side data (no GPU access). */
  private prepare(problem: GpuSinkhornProblem, opts: GpuSinkhornOptions): PreparedSolve {
    if (problem === null || typeof problem !== "object") throw new TypeError(`problem must be an object { x, y, a, b }, got ${kind(problem)}`);
    known(problem, "problem", "GpuSinkhorn.solve", PROBLEM_KEYS);
    const n = cloud(problem.x, "x", "GpuSinkhorn.solve");
    const m = cloud(problem.y, "y", "GpuSinkhorn.solve");
    const d = problem.x.d;
    if (d > 4) throw new RangeError(`x.d must be from 1 to 4 (the kernels hold four coordinates), got ${d}`);
    if (problem.y.d !== d) throw new RangeError(`y.d must equal x.d (${d}), got ${problem.y.d}`);
    const { w: a, f32: aF32 } = weights(problem.a, "a");
    const { w: b, f32: bF32 } = weights(problem.b, "b");
    sized(a.length, n, "a", "one weight per point of x");
    sized(b.length, m, "b", "one weight per point of y");
    const o = options<GpuSinkhornOptions>(opts, "opts", "GpuSinkhorn.solve", SOLVE_KEYS);
    const reg = num(o.reg, "reg");
    // ε lives in f32 on the device: NaN, ±Infinity, a value that rounds to 0 or
    // a subnormal would make the kernels divide by zero.
    if (!(reg > 0) || !(Math.fround(reg) >= F32_MIN_NORMAL) || !Number.isFinite(Math.fround(reg))) {
      throw new RangeError(`reg must be > 0 and finite in f32 (between ${F32_MIN_NORMAL} and ${F32_MAX}), got ${reg}`);
    }
    const maxIter = o.maxIter === undefined ? 1000 : u32(o.maxIter, "maxIter", 0);
    const tol = o.tol === undefined ? 1e-4 : num(o.tol, "tol");
    const scaling = o.epsilonScaling === undefined ? 0.5 : num(o.epsilonScaling, "epsilonScaling");
    const checkEvery = o.checkEvery === undefined ? 10 : u32(o.checkEvery, "checkEvery", 1);
    const levelSweeps = o.levelSweeps === undefined ? 5 : u32(o.levelSweeps, "levelSweeps", 1);
    const regM = o.regM === undefined ? Infinity : num(o.regM, "regM");
    const omega = o.omega === undefined ? 1 : num(o.omega, "omega");
    if (!Number.isFinite(tol) || tol < 0) throw new RangeError(`tol must be finite and non-negative, got ${tol}`);
    if (!(scaling === 0 || (scaling > 0 && scaling < 1))) throw new RangeError(`epsilonScaling must be 0 or in (0, 1), got ${scaling}`);
    if (!(regM === Infinity || (Number.isFinite(regM) && regM > 0))) throw new RangeError(`regM must be positive and finite, or Infinity for balanced OT, got ${regM}`);
    if (!Number.isFinite(omega) || !(omega >= 1 && omega < 2)) throw new RangeError(`omega must be in [1, 2), got ${omega}`);

    // Coordinates are stored as f32: a value that is finite as a double but
    // overflows f32 (1e40) becomes Infinity on the device, so test the f32 image.
    const pad4 = (pts: Float64Array, k: number, name: string) => {
      const out = new Float32Array(k * 4);
      for (let i = 0; i < k; i++) for (let c = 0; c < d; c++) {
        const v = pts[i * d + c];
        const f = Math.fround(v);
        if (!Number.isFinite(f)) {
          throw new RangeError(`${name}.coords[${i * d + c}] = ${v} is not finite as f32 (coordinates must be finite and within ±${F32_MAX})`);
        }
        out[i * 4 + c] = f;
      }
      return out;
    };
    const logw = (w: ArrayLike<number>, name: string) => {
      const out = new Float32Array(w.length);
      let sum = 0;
      for (let i = 0; i < w.length; i++) {
        const v = w[i];
        if (!(v >= 0) || !Number.isFinite(v)) throw new RangeError(`${name}: weights must be finite and non-negative`);
        sum += v;
        out[i] = v > 0 ? Math.log(v) : -1e30;
      }
      if (!(sum > 0) || !Number.isFinite(sum)) throw new RangeError(`${name}: weights must have a positive finite total mass`);
      return { logs: out, sum };
    };
    const xs = pad4(problem.x.coords, n, "x");
    const ys = pad4(problem.y.coords, m, "y");
    const { logs: logA, sum: massA } = logw(a, "a");
    const { logs: logB, sum: massB } = logw(b, "b");
    // f32 weights are the roundings of the caller's: each entry within 2⁻²⁴ of
    // it relative, so each total within 2⁻²⁴ of its own (the entries are ≥ 0)
    const slack = (aF32 ? F32_EPS * massA : 0) + (bF32 ? F32_EPS * massB : 0);
    const scale = Math.max(massA, massB);
    if (regM === Infinity && Math.abs(massA - massB) / scale > 1e-9 + slack / scale) {
      throw new RangeError(`balanced OT needs equal mass: sum(a)=${massA}, sum(b)=${massB}`);
    }
    // ε₀ = max C estimate: diameter² of the union bounding box.
    const lo = [Infinity, Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity, -Infinity];
    for (const arr of [xs, ys]) {
      for (let i = 0; i < arr.length; i += 4) for (let c = 0; c < 4; c++) {
        lo[c] = Math.min(lo[c], arr[i + c]);
        hi[c] = Math.max(hi[c], arr[i + c]);
      }
    }
    let diam2 = 0;
    for (let c = 0; c < 4; c++) diam2 += (hi[c] - lo[c]) ** 2;
    // Every pairwise ‖x−y‖² is ≤ diam2; if diam2 is not representable the
    // kernels would overflow to Infinity on the device.
    if (!(diam2 <= F32_MAX)) {
      throw new RangeError(`x and y: the squared diameter of the points (${diam2}) overflows f32 (max ${F32_MAX}); rescale them`);
    }
    // the kernels divide costs up to diam2 by ε = reg at the final level
    if (!(diam2 / reg <= F32_MAX)) {
      throw new RangeError(`reg=${reg} is too small for points whose squared diameter is ${diam2}: the cost over reg overflows f32 (max ${F32_MAX}); use a larger reg or rescale the points (the kernels need reg / max cost ≳ 1e-4)`);
    }
    // the largest buffers, against the device's limits (a fake device in tests has none)
    const limits = (this.device as { limits?: { maxStorageBufferBindingSize?: number; maxBufferSize?: number } }).limits;
    const largest = 16 * Math.max(n, m); // the points, as vec4<f32>
    const cap = Math.min(limits?.maxStorageBufferBindingSize ?? Infinity, limits?.maxBufferSize ?? Infinity);
    if (largest > cap) throw new RangeError(`x and y: ${Math.max(n, m)} points need a ${largest}-byte buffer, above this device's limit of ${cap} bytes`);

    // ε-scaling schedule: geometric from ε₀ down to reg. Bounded: a ratio so
    // close to 1 that the loop would not finish in any useful time (or never
    // moves, as for 1 − 1e-16) is rejected instead of looping.
    const schedule: number[] = [];
    if (scaling > 0 && scaling < 1) {
      let e = Math.max(diam2, reg);
      while (e > reg * (1 + 1e-6)) {
        if (schedule.length >= MAX_EPS_LEVELS - 1) {
          throw new RangeError(
            `epsilonScaling=${scaling} needs more than ${MAX_EPS_LEVELS} ε levels from ${diam2} down to reg=${reg}; use a smaller epsilonScaling (e.g. 0.5), 0 to disable scaling, or a larger reg`,
          );
        }
        schedule.push(e);
        e *= scaling;
      }
    }
    schedule.push(reg);

    return { n, m, d, xs, ys, logA, logB, a, massA, schedule, reg, maxIter, tol, checkEvery, levelSweeps, regM, omega };
  }

  /** Run a prepared solve; every buffer it creates goes into `owned` (destroyed by `solve`). */
  private async execute(p: PreparedSolve, owned: GPUBuffer[], t0: number): Promise<GpuSinkhornResult> {
    const { n, m, d, xs, ys, schedule, maxIter, tol, checkEvery, levelSweeps, regM, omega } = p;
    const dev = this.device;

    const mk = (data: Float32Array, usage: number) => {
      const buf = dev.createBuffer({ size: Math.max(16, data.byteLength), usage, mappedAtCreation: true });
      owned.push(buf);
      new Float32Array(buf.getMappedRange()).set(data);
      buf.unmap();
      return buf;
    };
    const mkEmpty = (size: number, usage: number) => {
      const buf = dev.createBuffer({ size, usage });
      owned.push(buf);
      return buf;
    };
    const S = GPUBufferUsage.STORAGE;
    const bufX = mk(xs, S);
    const bufY = mk(ys, S);
    const bufLogA = mk(p.logA, S);
    const bufLogB = mk(p.logB, S);
    const bufF = mk(new Float32Array(n), S | GPUBufferUsage.COPY_SRC);
    const bufG = mk(new Float32Array(m), S | GPUBufferUsage.COPY_SRC);
    const auxLen = 2 * Math.max(n, m);
    const bufAux = mk(new Float32Array(auxLen), S | GPUBufferUsage.COPY_SRC);
    const bufU = mkEmpty(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const readAux = mkEmpty(auxLen * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const readF = mkEmpty(Math.max(16, n * 4), GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    const readG = mkEmpty(Math.max(16, m * 4), GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);

    const bind = (out: GPUBuffer, inp: GPUBuffer, logIn: GPUBuffer, potIn: GPUBuffer, potOut: GPUBuffer, logOut: GPUBuffer) =>
      dev.createBindGroup({
        layout: this.layout,
        entries: [
          { binding: 0, resource: { buffer: bufU } },
          { binding: 1, resource: { buffer: out } },
          { binding: 2, resource: { buffer: inp } },
          { binding: 3, resource: { buffer: logIn } },
          { binding: 4, resource: { buffer: potIn } },
          { binding: 5, resource: { buffer: potOut } },
          { binding: 6, resource: { buffer: bufAux } },
          { binding: 7, resource: { buffer: logOut } },
        ],
      });
    const bgRow = bind(bufX, bufY, bufLogB, bufG, bufF, bufLogA); // → f
    const bgCol = bind(bufY, bufX, bufLogA, bufF, bufG, bufLogB); // → g

    // Uniforms are per-half-step (n_out/n_in swap), so keep two uniform
    // buffers rather than rewriting between dispatches inside one submit.
    const bufU2 = mkEmpty(32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const bgCol2 = dev.createBindGroup({
      layout: this.layout,
      entries: [
        { binding: 0, resource: { buffer: bufU2 } },
        { binding: 1, resource: { buffer: bufY } },
        { binding: 2, resource: { buffer: bufX } },
        { binding: 3, resource: { buffer: bufLogA } },
        { binding: 4, resource: { buffer: bufF } },
        { binding: 5, resource: { buffer: bufG } },
        { binding: 6, resource: { buffer: bufAux } },
        { binding: 7, resource: { buffer: bufLogB } },
      ],
    });
    void bgCol;

    const writeU = (buf: GPUBuffer, nOut: number, nIn: number, eps: number) => {
      const u32 = new Uint32Array([nOut, nIn, d, 0]);
      const damp = Number.isFinite(regM) ? regM / (regM + eps) : 1;
      const f32 = new Float32Array([eps, damp, omega, 0]);
      const bytes = new ArrayBuffer(32);
      new Uint32Array(bytes, 0, 4).set(u32);
      new Float32Array(bytes, 16, 4).set(f32);
      dev.queue.writeBuffer(buf, 0, bytes);
    };

    // A grid wider than the per-dimension limit wraps into a second
    // dimension; `softmin` handles WG / ROW_THREADS rows per workgroup,
    // `row_cost` WG.
    const grid = (g: number): [number, number] => (g <= MAX_GROUPS ? [g, 1] : [MAX_GROUPS, Math.ceil(g / MAX_GROUPS)]);
    const softminGroups = (rows: number): [number, number] => grid(Math.ceil(rows / (WG / ROW_THREADS)));
    /** Half-steps (row, column, row, column, …), plus a trailing row step if asked, in one pass. */
    const encodeSweeps = (enc: GPUCommandEncoder, sweeps: number, extraRow: boolean) => {
      const pass = enc.beginComputePass();
      pass.setPipeline(this.softmin);
      const step = (bg: GPUBindGroup, rows: number) => {
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(...softminGroups(rows));
      };
      for (let k = 0; k < sweeps; k++) {
        step(bgRow, n);
        step(bgCol2, m);
      }
      if (extraRow) step(bgRow, n);
      pass.end();
    };

    const a = p.a;
    let iterations = 0;
    let err = Infinity;
    let converged = false;
    for (let li = 0; li < schedule.length; li++) {
      const eps = schedule[li];
      const last = li === schedule.length - 1;
      writeU(bufU, n, m, eps);
      writeU(bufU2, m, n, eps);
      const budget = last ? maxIter : Math.min(maxIter, levelSweeps);
      // With maxIter 0, balanced OT checks the starting plan once (as sinkhorn
      // does); unbalanced OT, whose residual is a sweep's own movement, runs
      // no sweep and does not converge (as sinkhornUnbalanced does).
      if (budget === 0 && (!last || Number.isFinite(regM))) continue;
      let it = 0;
      do {
        const chunk = last ? Math.min(checkEvery, budget - it) : budget - it;
        const enc = dev.createCommandEncoder();
        // Residual of the row marginal *after* the last g-step needs one more
        // row softmin; reuse the aux written by the next row step instead:
        // run one extra row half-step whose output we keep (it only moves f
        // closer to the fixed point).
        encodeSweeps(enc, chunk, last);
        if (last) enc.copyBufferToBuffer(bufAux, 0, readAux, 0, 2 * n * 4);
        dev.queue.submit([enc.finish()]);
        it += chunk;
        iterations += chunk;
        if (last) {
          await readAux.mapAsync(GPUMapMode.READ, 0, 2 * n * 4);
          const r = new Float32Array(readAux.getMappedRange(0, 2 * n * 4));
          let e = 0;
          if (Number.isFinite(regM)) {
            // Unbalanced: marginals are free; stop on the fixed-point residual max|Δf|/ε.
            for (let i = 0; i < n; i++) e = Math.max(e, r[n + i]);
            e /= p.reg;
          } else {
            for (let i = 0; i < n; i++) e += a[i] * r[i];
          }
          readAux.unmap();
          err = e;
          if (e <= tol) {
            converged = true;
            break;
          }
        }
      } while (it < budget);
    }
    // Transport cost and mass of the final plan, plus potentials.
    {
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.rowCost);
      pass.setBindGroup(0, bgRow);
      pass.dispatchWorkgroups(...grid(Math.ceil(n / WG)));
      pass.end();
      enc.copyBufferToBuffer(bufAux, 0, readAux, 0, 2 * n * 4);
      enc.copyBufferToBuffer(bufF, 0, readF, 0, n * 4);
      enc.copyBufferToBuffer(bufG, 0, readG, 0, m * 4);
      dev.queue.submit([enc.finish()]);
    }
    await Promise.all([
      readAux.mapAsync(GPUMapMode.READ, 0, 2 * n * 4),
      readF.mapAsync(GPUMapMode.READ, 0, n * 4),
      readG.mapAsync(GPUMapMode.READ, 0, m * 4),
    ]);
    const aux = new Float32Array(readAux.getMappedRange(0, 2 * n * 4));
    let cost = 0;
    let mass = 0;
    // Pairwise (Kahan-free) f64 accumulation of f32 partials.
    for (let i = 0; i < n; i++) {
      cost += aux[i];
      mass += aux[n + i];
    }
    const f = new Float32Array(readF.getMappedRange(0, n * 4)).slice();
    const g = new Float32Array(readG.getMappedRange(0, m * 4)).slice();
    readAux.unmap();
    readF.unmap();
    readG.unmap();
    // balanced: a residual within tol implies a mass within tol of Σa; a plan
    // whose mass is not (f32 kernels outside their range) has not converged
    if (regM === Infinity && !(Math.abs(mass - p.massA) <= tol)) converged = false;
    return { f, g, transportCost: cost, mass, stoppingResidual: err, iterations, converged, timeMs: performance.now() - t0 };
  }
}
