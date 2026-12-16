/// <reference lib="esnext.disposable" preserve="true" />
// (The classes declare [Symbol.dispose], which needs the lib's Symbol.dispose in
// the user's program; the reference above brings it with the declarations.)
/**
 * Experimental: f32 matrix product on WebGPU (matmul.wgsl), the building
 * block for Gromov–Wasserstein's gradient `C1 · P · C2ᵀ`. Products too small
 * to repay a GPU round trip run in wasm instead (a register-tiled f32 SIMD
 * product).
 *
 * f32 only: the relative error is about √k · 2⁻²⁴ of the largest |C| entry,
 * so it is not a drop-in for the f64 CPU solver (whose outer tolerance 1e-9
 * sits below that noise floor). Both paths are tested against the f64
 * product.
 *
 * Two ways to call it: `multiply` / `chain` take host arrays and return a host
 * array (upload, product, readback per call); `upload` / `product` / `read`
 * keep matrices on the GPU, so a product of resident matrices costs one
 * dispatch, without transfers.
 */
import { MATMUL_WGSL } from "./matmul_wgsl.js";
import { load, need } from "../src/load.js";
import { ensureDisposeKeys } from "../src/dispose_keys.js";
import { f32 as floats, kind, num, options as checkOptions, typedName } from "../src/check.js";
import { matmul_f32 } from "../pkg/ot_wasm.js";

// The declarations name GPUDevice and GPUBuffer. A program without
// @webgpu/types could not compile them with skipLibCheck off; these empty
// interfaces give the names a meaning there and merge with @webgpu/types'
// declarations where that is present.
declare global {
  interface GPUDevice {}
  interface GPUBuffer {}
}

/** Tile of C per workgroup (gpu/matmul.wgsl). */
const TILE_ROWS = 32;
const TILE_COLS = 64;
/**
 * Products of at most this many floating-point operations (2·n·k·m, summed
 * over a chain) run in wasm: the default crossover, at square matrices of
 * n = 200, a little below where the two paths of `multiply` took the same
 * time (about 2·212³ flops; at 2·200³ the wasm path took 0.41 ms and the GPU
 * path 0.44 to 0.50). Measured on 2026-11-27 on an Apple M2 Ultra in
 * Chromium 156 on Metal, A/B interleaved, at a 1-minute load average of 11
 * to 14, with the wasm of 4b56b1c and of 5211c22: the tiles past the last
 * full panel moved the crossover of sizes that 16 does not divide from
 * about 2·190³; sizes that 16 divides cross at about 2·224³ with either.
 */
const CPU_MAX_FLOPS = 2 * 200 ** 3;

/** Usage of matrix buffers (a function: GPUBufferUsage does not exist where WebGPU does not, e.g. Node). */
const storage = (): number => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
/** Results of at least this many floats are written once before the readback completes (see readBack). */
const PRETOUCH = 1 << 16;
/** Row stride on the device in floats: rows are padded with zeros to whole vec4. */
const stride = (cols: number): number => Math.ceil(cols / 4) * 4;
const isDim = (x: number): boolean => Number.isInteger(x) && x >= 1;
/** A typed array of numbers (not BigInt). */
type Numbers = Float32Array | Float64Array | Int8Array | Uint8Array | Uint8ClampedArray | Int16Array | Uint16Array | Int32Array | Uint32Array;
/** Matrix entries: a typed array of numbers as it is (from any realm), an array-like of numbers as a `Float32Array`. */
const entries = (v: unknown, name: string): Numbers => {
  const t = typedName(v);
  return t !== undefined && !t.startsWith("Big") ? (v as Numbers) : floats(v, name);
};
/** The entries as a `Float32Array`, for the wasm product. */
const asF32 = (v: Numbers): Float32Array => (typedName(v) === "Float32Array" ? (v as Float32Array) : Float32Array.from(v));
/** A rejected promise of the error `f` throws, else what it returns. */
const settle = <T>(f: () => Promise<T>): Promise<T> => {
  try {
    return f();
  } catch (e) {
    return Promise.reject(e);
  }
};

/**
 * A row-major f32 matrix in GPU memory, made by {@link GpuMatmul.upload} or
 * {@link GpuMatmul.product}. Free it with {@link GpuMatrix.dispose}, or
 * declare it with `using` to free it at the end of the block.
 */
export class GpuMatrix {
  private disposed = false;
  /** Same as {@link GpuMatrix.dispose}, for `using`. */
  declare [Symbol.dispose]: () => void;

  /** @internal */
  constructor(
    /** @internal */ readonly owner: GpuMatmul,
    /** @internal */ readonly buffer: GPUBuffer,
    /** Rows. */
    readonly rows: number,
    /** Columns. */
    readonly cols: number,
  ) {
    ensureDisposeKeys(GpuMatrix.prototype, disposeThis);
  }

  /** Free the GPU memory; the matrix cannot be used afterwards. Calling it again does nothing. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.buffer.destroy();
  }

  /** @internal */
  get alive(): boolean {
    return !this.disposed;
  }
}

/** The method `using` calls, under the keys of src/dispose_keys.ts. */
function disposeThis(this: { dispose(): void }): void {
  this.dispose();
}

/** Options of {@link GpuMatmul.create}. */
export interface GpuMatmulOptions {
  /**
   * Applies to `multiply` and `chain` with host arrays. Calls with at most this
   * many operations (2·n·k·m per product, summed for a chain) run in wasm.
   * The default is the measured crossover, 2·200³. Zero sends every such call
   * to the GPU and `Infinity` sends all of them to wasm. Host calls share
   * buffers and run one at a time. `product` always runs on the GPU.
   */
  cpuMaxFlops?: number;
}

/**
 * f32 matrix products on WebGPU, with small host-array products in wasm. Free its
 * buffers (and the device it created, if it created one) with
 * {@link GpuMatmul.dispose}, or declare it with `using`.
 */
export class GpuMatmul {
  /** Same as {@link GpuMatmul.dispose}, for `using`. */
  declare [Symbol.dispose]: () => void;
  /** Device buffers kept between calls (grown when a call needs more), so a call allocates nothing. */
  private readonly pool = new Map<string, GPUBuffer>();
  /** Calls with host arrays run one at a time: they share the pooled buffers. */
  private queue: Promise<unknown> = Promise.resolve();
  /** Upload staging buffer, mapped again as soon as a call has submitted its copies, so the next call writes without waiting. */
  private staging: GPUBuffer | null = null;
  private stagingMapped: Promise<void> = Promise.resolve();
  private readonly cpuMaxFlops: number;
  private disposed = false;

  private constructor(
    /** The device the kernel runs on. */
    readonly device: GPUDevice,
    private readonly pipeline: GPUComputePipeline,
    options: GpuMatmulOptions,
    /** Whether `create` made the device (then `dispose` destroys it). */
    private readonly ownsDevice: boolean,
  ) {
    this.cpuMaxFlops = options.cpuMaxFlops ?? CPU_MAX_FLOPS;
    ensureDisposeKeys(GpuMatmul.prototype, disposeThis);
  }

  /**
   * Compile the kernel on `device` (by default a new device with the
   * adapter's largest buffer limits, which {@link GpuMatmul.dispose} then
   * destroys) and load the wasm module for the small products (call `load`
   * first if it needs a custom source).
   */
  static async create(device?: GPUDevice, options?: GpuMatmulOptions): Promise<GpuMatmul> {
    if (device !== undefined && typeof (device as { createShaderModule?: unknown } | null)?.createShaderModule !== "function")
      throw new TypeError(`GpuMatmul.create: device must be a GPUDevice, got ${kind(device)}`);
    const o = checkOptions<GpuMatmulOptions>(options, "options", "GpuMatmul.create", ["cpuMaxFlops"]);
    if (o.cpuMaxFlops !== undefined && !(num(o.cpuMaxFlops, "cpuMaxFlops") >= 0)) throw new RangeError(`cpuMaxFlops must be ≥ 0 (or Infinity), got ${o.cpuMaxFlops}`);
    await load();
    const owns = !device;
    if (!device) {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw new Error("WebGPU adapter not available");
      device = await adapter.requestDevice({
        requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
      });
    }
    const module = device.createShaderModule({ code: MATMUL_WGSL, label: "topolab OT matmul" });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error("WGSL compile error: " + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; "));
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "matmul" } });
    return new GpuMatmul(device, pipeline, o, owns);
  }

  /**
   * `C = A · B` (A n×k, B k×m, row-major). Float32Array inputs skip a
   * conversion. Every argument error is a rejection, never a synchronous
   * throw.
   */
  multiply(a: ArrayLike<number>, b: ArrayLike<number>, n: number, k: number, m: number): Promise<Float32Array> {
    return settle(() => {
      this.live();
      for (const [v, name] of [[n, "n"], [k, "k"], [m, "m"]] as const)
        if (!isDim(num(v, name))) throw new RangeError(`${name} must be a positive integer, got ${v}`);
      const A = entries(a, "a"), B = entries(b, "b");
      if (A.length !== n * k) throw new RangeError(`a must have n · k = ${n * k} entries (${n}×${k}), got length ${A.length}`);
      if (B.length !== k * m) throw new RangeError(`b must have k · m = ${k * m} entries (${k}×${m}), got length ${B.length}`);
      // small products straight to wasm
      if (2 * n * k * m <= this.cpuMaxFlops) {
        need();
        return Promise.resolve(matmul_f32(asF32(A), asF32(B), n, k, m));
      }
      return this.serial(() => this.run([A, B], [[n, k], [k, m]]));
    });
  }

  /**
   * `A₁ · A₂ · … ` for row-major matrices with `shapes[i] = [rows, cols]`; on
   * the GPU the intermediates stay on the device. Every argument error is a
   * rejection, never a synchronous throw.
   */
  chain(mats: ArrayLike<number>[], shapes: [number, number][]): Promise<Float32Array> {
    return settle(() => {
      this.live();
      if (!Array.isArray(mats) || !Array.isArray(shapes)) throw new TypeError("mats and shapes must be arrays");
      if (mats.length < 2 || mats.length !== shapes.length) throw new RangeError(`mats and shapes must list the same number (≥ 2) of matrices, got ${mats.length} and ${shapes.length}`);
      const M: Numbers[] = [];
      let flops = 0;
      for (let i = 0; i < mats.length; i++) {
        if (!Array.isArray(shapes[i]) || shapes[i].length !== 2) throw new TypeError(`shapes[${i}] must be [rows, cols], got ${kind(shapes[i])}`);
        const [r, c] = shapes[i];
        num(r, `shapes[${i}][0]`);
        num(c, `shapes[${i}][1]`);
        M.push(entries(mats[i], `mats[${i}]`));
        if (!(isDim(r) && isDim(c)) || M[i].length !== r * c) throw new RangeError(`mats[${i}] is not ${r}×${c} (shapes[${i}]), length ${M[i].length}`);
        if (i > 0 && shapes[i - 1][1] !== r) throw new RangeError(`shapes[${i}] has ${r} rows, shapes[${i - 1}] ${shapes[i - 1][1]} columns`);
        if (i > 0) flops += 2 * shapes[0][0] * r * c;
      }
      if (flops <= this.cpuMaxFlops) {
        need();
        let left = asF32(M[0]);
        for (let i = 1; i < M.length; i++) left = matmul_f32(left, asF32(M[i]), shapes[0][0], shapes[i][0], shapes[i][1]);
        return Promise.resolve(left);
      }
      return this.serial(() => this.run(M, shapes));
    });
  }

  /** Copy a row-major `rows × cols` matrix to the GPU. */
  upload(data: ArrayLike<number>, rows: number, cols: number): GpuMatrix {
    this.live();
    num(rows, "rows");
    num(cols, "cols");
    let src = asF32(entries(data, "data"));
    if (!(isDim(rows) && isDim(cols)) || src.length !== rows * cols) throw new RangeError(`data is not ${rows}×${cols} (length ${src.length})`);
    const mat = this.matrix(rows, cols);
    const ld = stride(cols);
    if (ld !== cols) {
      const padded = new Float32Array(rows * ld);
      for (let r = 0; r < rows; r++) padded.set(src.subarray(r * cols, (r + 1) * cols), r * ld);
      src = padded;
    }
    this.device.queue.writeBuffer(mat.buffer, 0, src.buffer, src.byteOffset, src.byteLength);
    return mat;
  }

  /**
   * `A · B` of two matrices on the GPU, into `out` when given (it must be
   * `a.rows × b.cols` and differ from both). Queued, not awaited: the result
   * can be used in further products at once; {@link sync} waits for the GPU,
   * {@link read} copies a result back.
   */
  product(a: GpuMatrix, b: GpuMatrix, out?: GpuMatrix): GpuMatrix {
    this.live();
    this.check(a, "a");
    this.check(b, "b");
    if (a.cols !== b.rows) throw new RangeError(`a and b: inner dimensions differ (${a.rows}×${a.cols} · ${b.rows}×${b.cols})`);
    if (out !== undefined) {
      this.check(out, "out");
      if (out.rows !== a.rows || out.cols !== b.cols) throw new RangeError(`out is ${out.rows}×${out.cols}, the product ${a.rows}×${b.cols}`);
      if (out === a || out === b) throw new RangeError("out must not be an operand");
    }
    const c = out ?? this.matrix(a.rows, b.cols);
    const enc = this.device.createCommandEncoder();
    const dims = this.encode(enc, a.buffer, b.buffer, c.buffer, a.rows, a.cols, b.cols);
    this.device.queue.submit([enc.finish()]);
    dims.destroy();
    return c;
  }

  /** A host copy of a matrix on the GPU (after every product queued before it). */
  read(mat: GpuMatrix): Promise<Float32Array> {
    try {
      this.live();
      this.check(mat, "mat");
    } catch (e) {
      return Promise.reject(e);
    }
    return this.serial(() => {
      const enc = this.device.createCommandEncoder();
      return this.readBack(enc, mat.buffer, mat.rows, mat.cols);
    });
  }

  /** Resolves when every product submitted so far has run on the GPU; rejects once disposed, as every other call does. */
  sync(): Promise<void> {
    return settle(() => {
      this.live();
      // on a device passed in, dispose() leaves the device alive: check again when the GPU is done
      return this.device.queue.onSubmittedWorkDone().then(() => this.live());
    });
  }

  /**
   * Free the pooled device buffers, and destroy the device if `create` made
   * it (every matrix on it goes with it). Matrices on a device you passed in
   * are yours to dispose. Every later call throws or rejects, `sync()` and
   * calls still waiting for the GPU included. Calling it again does nothing.
   */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const b of this.pool.values()) b.destroy();
    this.pool.clear();
    this.staging?.destroy();
    this.staging = null;
    this.stagingMapped = Promise.resolve();
    if (this.ownsDevice) this.device.destroy();
  }

  /** Throw once disposed. */
  private live(): void {
    if (this.disposed) throw new Error("GpuMatmul has been disposed");
  }

  private serial<T>(f: () => Promise<T>): Promise<T> {
    const run = this.queue.then(f);
    this.queue = run.catch(() => undefined);
    return run;
  }

  private check(mat: GpuMatrix, name: string): void {
    if (!(mat instanceof GpuMatrix)) throw new TypeError(`${name} must be a GpuMatrix`);
    if (mat.owner !== this) throw new RangeError(`${name} belongs to another GpuMatmul`);
    if (!mat.alive) throw new RangeError(`${name} has been disposed`);
  }

  /** A new zeroed device matrix. */
  private matrix(rows: number, cols: number): GpuMatrix {
    const bytes = rows * stride(cols) * 4;
    if (bytes > this.device.limits.maxStorageBufferBindingSize) throw new RangeError(`a ${rows}×${cols} matrix exceeds the device's storage binding limit`);
    return new GpuMatrix(this, this.device.createBuffer({ size: Math.max(16, bytes), usage: storage() }), rows, cols);
  }

  /** A pooled buffer of at least `bytes` for `role`. */
  private buffer(role: string, bytes: number, usage: number): GPUBuffer {
    const size = Math.max(16, Math.ceil(bytes / 16) * 16);
    const have = this.pool.get(role);
    if (have && have.size >= size) return have;
    have?.destroy();
    const buf = this.device.createBuffer({ size, usage });
    this.pool.set(role, buf);
    return buf;
  }

  /** The workgroup grid of an `n × m` product, a `RangeError` if the device cannot dispatch it. */
  private groups(n: number, m: number): [number, number] {
    const gx = Math.ceil(m / TILE_COLS), gy = Math.ceil(n / TILE_ROWS);
    const max = this.device.limits.maxComputeWorkgroupsPerDimension;
    if (gx > max || gy > max) throw new RangeError(`a ${n}×${m} product needs more workgroups than the device dispatches`);
    return [gx, gy];
  }

  /** Encode `C = A · B` (n×k · k×m, padded rows) into `enc`; returns the dims uniform, to destroy after the submit. */
  private encode(enc: GPUCommandEncoder, a: GPUBuffer, b: GPUBuffer, c: GPUBuffer, n: number, k: number, m: number): GPUBuffer {
    const [gx, gy] = this.groups(n, m);
    const dims = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM, mappedAtCreation: true });
    new Uint32Array(dims.getMappedRange()).set([n, k, m, stride(k), stride(m), stride(m)]);
    dims.unmap();
    const bg = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: dims } },
        { binding: 1, resource: { buffer: a, size: Math.max(16, n * stride(k) * 4) } },
        { binding: 2, resource: { buffer: b, size: Math.max(16, k * stride(m) * 4) } },
        { binding: 3, resource: { buffer: c, size: Math.max(16, n * stride(m) * 4) } },
      ],
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(gx, gy);
    pass.end();
    return dims;
  }

  private async run(mats: Numbers[], shapes: [number, number][]): Promise<Float32Array> {
    this.live();
    const dev = this.device;
    const sizes = shapes.map(([r, c]) => r * stride(c) * 4);
    const total = sizes.reduce((p, q) => p + q, 0);
    for (const s of sizes) if (s > dev.limits.maxStorageBufferBindingSize) throw new RangeError("a matrix exceeds the device's storage binding limit");
    // every product's grid, checked before the staging buffer is touched
    for (let i = 1; i < shapes.length; i++) this.groups(shapes[0][0], shapes[i][1]);
    // Inputs go through one staging buffer, reused across calls and written
    // while mapped, so each input is written once, straight into memory the
    // GPU copies from (queue.writeBuffer would take a copy of it first).
    if (!this.staging || this.staging.size < total) {
      this.staging?.destroy();
      this.staging = dev.createBuffer({ size: Math.max(16, Math.ceil(total / 16) * 16), usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    } else {
      await this.stagingMapped;
      // dispose() may have run meanwhile
      this.live();
    }
    const staging = this.staging!;
    const enc = dev.createCommandEncoder();
    const ins: GPUBuffer[] = [];
    try {
      const host = new Float32Array(staging.getMappedRange(0, total));
      let off = 0;
      for (let i = 0; i < mats.length; i++) {
        const [rows, cols] = shapes[i];
        const ld = stride(cols);
        if (ld === cols) {
          host.set(mats[i], off / 4);
        } else {
          const src = mats[i];
          for (let r = 0; r < rows; r++) {
            host.set(src.subarray(r * cols, (r + 1) * cols), off / 4 + r * ld);
            host.fill(0, off / 4 + r * ld + cols, off / 4 + (r + 1) * ld);
          }
        }
        const buf = this.buffer(`in${i}`, sizes[i], storage());
        enc.copyBufferToBuffer(staging, off, buf, 0, sizes[i]);
        ins.push(buf);
        off += sizes[i];
      }
    } catch (e) {
      // never leave a half-written, still-mapped staging buffer for the next call
      staging.destroy();
      this.staging = null;
      throw e;
    }
    staging.unmap();
    let left = ins[0];
    let [n, k] = shapes[0];
    const uniforms: GPUBuffer[] = [];
    try {
      for (let i = 1; i < mats.length; i++) {
        const m = shapes[i][1];
        const out = this.buffer(`out${i % 2}`, n * stride(m) * 4, storage());
        uniforms.push(this.encode(enc, left, ins[i], out, n, k, m));
        left = out;
        k = m;
      }
    } catch (e) {
      // the staging buffer is unmapped: the next call makes a new, mapped one
      for (const u of uniforms) u.destroy();
      staging.destroy();
      this.staging = null;
      this.stagingMapped = Promise.resolve();
      throw e;
    }
    const result = this.readBack(enc, left, n, k, () => {
      for (const u of uniforms) u.destroy();
      // the copies out of the staging buffer are queued; map it for the next call meanwhile
      this.stagingMapped = staging.mapAsync(GPUMapMode.WRITE).catch(() => undefined);
    });
    return result;
  }

  /** Copy `rows × cols` (padded rows) from `src` to the host, submitting `enc` (and calling `submitted` after the submit). */
  private async readBack(enc: GPUCommandEncoder, src: GPUBuffer, rows: number, cols: number, submitted?: () => void): Promise<Float32Array> {
    this.live();
    const ld = stride(cols);
    const bytes = rows * ld * 4;
    const read = this.buffer("read", bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    enc.copyBufferToBuffer(src, 0, read, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    submitted?.();
    // The result array is allocated and written once while the GPU works:
    // first writes to fresh memory fault its pages in, which would otherwise
    // happen while copying out of the mapping after the wait.
    const out = new Float32Array(rows * cols);
    if (out.length >= PRETOUCH) out.fill(0);
    try {
      await read.mapAsync(GPUMapMode.READ, 0, bytes);
    } catch (e) {
      // dispose() destroyed the buffer meanwhile: say so
      this.live();
      throw e;
    }
    // dispose() may also have run after the mapping settled
    this.live();
    const dev = new Float32Array(read.getMappedRange(0, bytes));
    if (ld === cols) {
      out.set(dev);
    } else {
      for (let r = 0; r < rows; r++) out.set(dev.subarray(r * ld, r * ld + cols), r * cols);
    }
    read.unmap();
    return out;
  }
}
