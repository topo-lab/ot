/// <reference lib="esnext.disposable" preserve="true" />
// (The classes declare [Symbol.dispose], which needs the lib's Symbol.dispose in
// the user's program; the reference above brings it with the declarations.)
/**
 * Experimental: f32 matrix product on WebGPU (gpu/matmul.wgsl), the building
 * block for Gromov–Wasserstein's gradient `C1 · P · C2ᵀ`. Products too small
 * to repay a GPU round trip run in wasm instead (`ot_core::linalg::matmul_f32`,
 * register-tiled f32 SIMD).
 *
 * f32 only: the relative error is about √k · 2⁻²⁴ of the largest |C| entry,
 * so it is not a drop-in for the f64 CPU solver (whose outer tolerance 1e-9
 * sits below that noise floor). Parity with the f64 product is tested in
 * test/gpu_parity.html for both paths.
 *
 * Two ways to call it: `multiply` / `chain` take host arrays and return a host
 * array (upload, product, readback per call); `upload` / `product` / `read`
 * keep matrices on the GPU, so a product of resident matrices costs one
 * dispatch, without transfers.
 */
import { MATMUL_WGSL } from "./matmul_wgsl.js";
import { load, need } from "../src/load.js";
import { ensureDisposeKeys } from "../src/dispose_keys.js";
import { num, options as checkOptions } from "../src/check.js";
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
 * over a chain) run in wasm. Measured on an Apple M2 Ultra in Chrome 154, the
 * two paths take the same time at n ≈ 190 for square matrices (0.36 ms): wasm
 * runs at 40–45 GFLOP/s, and a GPU call with its transfers costs at least
 * ~0.3 ms. The default sits a little below, at n = 180.
 */
const CPU_MAX_FLOPS = 2 * 180 ** 3;

/** Usage of matrix buffers (a function: GPUBufferUsage does not exist where WebGPU does not, e.g. Node). */
const storage = (): number => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
/** Results of at least this many floats are written once before the readback completes (see readBack). */
const PRETOUCH = 1 << 16;
/** Row stride on the device in floats: rows are padded with zeros to whole vec4. */
const stride = (cols: number): number => Math.ceil(cols / 4) * 4;
const f32 = (x: ArrayLike<number>): Float32Array => (x instanceof Float32Array ? x : Float32Array.from(x));
const isDim = (x: number): boolean => Number.isInteger(x) && x >= 1;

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
   * Products of at most this many floating-point operations (2·n·k·m) run in
   * wasm instead of on the GPU. Default: the measured crossover, 2·180³.
   * 0 sends every product to the GPU, `Infinity` every product to wasm.
   */
  cpuMaxFlops?: number;
}

/**
 * f32 matrix products on WebGPU, with small products in wasm. Free its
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

  /** `C = A · B` (A n×k, B k×m, row-major). Float32Array inputs skip a conversion. */
  multiply(a: ArrayLike<number>, b: ArrayLike<number>, n: number, k: number, m: number): Promise<Float32Array> {
    // small products straight to wasm (the general path costs ~0.1 µs more, a sixth of n = 8)
    if (!this.disposed && 2 * n * k * m <= this.cpuMaxFlops && isDim(n) && isDim(k) && isDim(m) && a.length === n * k && b.length === k * m) {
      try {
        need();
        return Promise.resolve(matmul_f32(f32(a), f32(b), n, k, m));
      } catch (e) {
        return Promise.reject(e);
      }
    }
    return this.chain([a, b], [[n, k], [k, m]]);
  }

  /** `A₁ · A₂ · … ` for row-major matrices with `shapes[i] = [rows, cols]`; on the GPU the intermediates stay on the device. */
  chain(mats: ArrayLike<number>[], shapes: [number, number][]): Promise<Float32Array> {
    try {
      this.live();
    } catch (e) {
      return Promise.reject(e);
    }
    if (!Array.isArray(mats) || !Array.isArray(shapes)) return Promise.reject(new TypeError("mats and shapes must be arrays"));
    if (mats.length < 2 || mats.length !== shapes.length) return Promise.reject(new RangeError(`mats and shapes must list the same number (≥ 2) of matrices, got ${mats.length} and ${shapes.length}`));
    let flops = 0;
    for (let i = 0; i < mats.length; i++) {
      const [r, c] = shapes[i];
      if (!(isDim(r) && isDim(c)) || mats[i].length !== r * c) return Promise.reject(new RangeError(`mats[${i}] is not ${r}×${c} (shapes[${i}]), length ${mats[i].length}`));
      if (i > 0 && shapes[i - 1][1] !== r) return Promise.reject(new RangeError(`shapes[${i}] has ${r} rows, shapes[${i - 1}] ${shapes[i - 1][1]} columns`));
      if (i > 0) flops += 2 * shapes[0][0] * r * c;
    }
    if (flops <= this.cpuMaxFlops) {
      try {
        need();
        let left = f32(mats[0]);
        for (let i = 1; i < mats.length; i++) left = matmul_f32(left, f32(mats[i]), shapes[0][0], shapes[i][0], shapes[i][1]);
        return Promise.resolve(left);
      } catch (e) {
        return Promise.reject(e);
      }
    }
    return this.serial(() => this.run(mats, shapes));
  }

  /** Copy a row-major `rows × cols` matrix to the GPU. */
  upload(data: ArrayLike<number>, rows: number, cols: number): GpuMatrix {
    this.live();
    if (!(isDim(rows) && isDim(cols)) || data.length !== rows * cols) throw new RangeError(`data is not ${rows}×${cols} (length ${data.length})`);
    const mat = this.matrix(rows, cols);
    const ld = stride(cols);
    let src = f32(data);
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

  /** Resolves when every product submitted so far has run on the GPU. */
  sync(): Promise<void> {
    return this.device.queue.onSubmittedWorkDone();
  }

  /**
   * Free the pooled device buffers, and destroy the device if `create` made
   * it (every matrix on it goes with it). Matrices on a device you passed in
   * are yours to dispose. Every later call throws. Calling it again does
   * nothing.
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

  /** Encode `C = A · B` (n×k · k×m, padded rows) into `enc`; returns the dims uniform, to destroy after the submit. */
  private encode(enc: GPUCommandEncoder, a: GPUBuffer, b: GPUBuffer, c: GPUBuffer, n: number, k: number, m: number): GPUBuffer {
    const gx = Math.ceil(m / TILE_COLS), gy = Math.ceil(n / TILE_ROWS);
    const max = this.device.limits.maxComputeWorkgroupsPerDimension;
    if (gx > max || gy > max) throw new RangeError(`a ${n}×${m} product needs more workgroups than the device dispatches`);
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

  private async run(mats: ArrayLike<number>[], shapes: [number, number][]): Promise<Float32Array> {
    const dev = this.device;
    const sizes = shapes.map(([r, c]) => r * stride(c) * 4);
    const total = sizes.reduce((p, q) => p + q, 0);
    for (const s of sizes) if (s > dev.limits.maxStorageBufferBindingSize) throw new RangeError("a matrix exceeds the device's storage binding limit");
    // Inputs go through one staging buffer, written while mapped: half the
    // time of queue.writeBuffer from 1 MB up (16 MB: 1.3 instead of 2.8 ms).
    if (!this.staging || this.staging.size < total) {
      this.staging?.destroy();
      this.staging = dev.createBuffer({ size: Math.max(16, Math.ceil(total / 16) * 16), usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    } else {
      await this.stagingMapped;
    }
    const staging = this.staging;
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
          const src = mats[i] instanceof Float32Array || mats[i] instanceof Float64Array ? (mats[i] as Float32Array | Float64Array) : Float32Array.from(mats[i]);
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
    for (let i = 1; i < mats.length; i++) {
      const m = shapes[i][1];
      const out = this.buffer(`out${i % 2}`, n * stride(m) * 4, storage());
      uniforms.push(this.encode(enc, left, ins[i], out, n, k, m));
      left = out;
      k = m;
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
    const ld = stride(cols);
    const bytes = rows * ld * 4;
    const read = this.buffer("read", bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    enc.copyBufferToBuffer(src, 0, read, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    submitted?.();
    // The result array is allocated and written once while the GPU works:
    // first writes to fresh memory fault its pages in, 1.5 of the 2.6 ms that
    // copying 16 MB out of the mapping took after the wait.
    const out = new Float32Array(rows * cols);
    if (out.length >= PRETOUCH) out.fill(0);
    await read.mapAsync(GPUMapMode.READ, 0, bytes);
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
