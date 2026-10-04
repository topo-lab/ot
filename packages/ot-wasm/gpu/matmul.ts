/**
 * Experimental: tiled f32 matrix product on WebGPU (gpu/matmul.wgsl), the
 * building block for Gromov–Wasserstein's gradient `D₁ · P · D₂ᵀ`.
 *
 * f32 only: the relative error is about √k · 2⁻²⁴ of the largest |C| entry,
 * so it is not a drop-in for the f64 CPU solver (whose outer tolerance 1e-9
 * sits below that noise floor). Parity with the f64 product is tested in
 * test/gpu_parity.html.
 */
import { MATMUL_WGSL } from "./matmul_wgsl.js";

const TS = 64;

export class GpuMatmul {
  /** Device buffers kept between calls (grown when a call needs more), so a call allocates nothing. */
  private readonly pool = new Map<string, GPUBuffer>();
  /** Calls run one at a time: they share the pooled buffers. */
  private queue: Promise<unknown> = Promise.resolve();

  private constructor(
    readonly device: GPUDevice,
    private readonly pipeline: GPUComputePipeline,
  ) {}

  static async create(device?: GPUDevice): Promise<GpuMatmul> {
    if (!device) {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) throw new Error("WebGPU adapter not available");
      device = await adapter.requestDevice();
    }
    const module = device.createShaderModule({ code: MATMUL_WGSL, label: "ot-wasm matmul" });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length) throw new Error("WGSL compile error: " + errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; "));
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "matmul" } });
    return new GpuMatmul(device, pipeline);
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

  /** `A₁ · A₂ · … ` for row-major matrices with `shapes[i] = [rows, cols]`; intermediates stay on the device. */
  chain(mats: ArrayLike<number>[], shapes: [number, number][]): Promise<Float32Array> {
    if (mats.length < 2 || mats.length !== shapes.length) return Promise.reject(new Error("GpuMatmul: need ≥ 2 matrices with shapes"));
    for (let i = 0; i < mats.length; i++) {
      const [r, c] = shapes[i];
      if (!(r >= 1 && c >= 1) || mats[i].length !== r * c) return Promise.reject(new Error(`GpuMatmul: matrix ${i} is not ${r}×${c}`));
      if (i > 0 && shapes[i - 1][1] !== r) return Promise.reject(new Error(`GpuMatmul: inner dimensions differ at ${i}`));
    }
    const run = this.queue.then(() => this.run(mats, shapes));
    this.queue = run.catch(() => undefined);
    return run;
  }

  private async run(mats: ArrayLike<number>[], shapes: [number, number][]): Promise<Float32Array> {
    const dev = this.device;
    const STORAGE = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    // float32 inputs are uploaded as they are; anything else is converted once
    const upload = (role: string, data: ArrayLike<number>) => {
      const buf = this.buffer(role, data.length * 4, STORAGE);
      const f32 = data instanceof Float32Array ? data : Float32Array.from(data);
      dev.queue.writeBuffer(buf, 0, f32.buffer, f32.byteOffset, f32.byteLength);
      return buf;
    };
    const enc = dev.createCommandEncoder();
    let left = upload("in0", mats[0]);
    let [n, k] = shapes[0];
    for (let i = 1; i < mats.length; i++) {
      const m = shapes[i][1];
      const right = upload(`in${i}`, mats[i]);
      const out = this.buffer(`out${i % 2}`, n * m * 4, STORAGE);
      const dims = this.buffer(`dims${i}`, 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      dev.queue.writeBuffer(dims, 0, new Uint32Array([n, k, m, 0]));
      const bg = dev.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: dims, size: 16 } },
          { binding: 1, resource: { buffer: left, size: Math.max(16, n * k * 4) } },
          { binding: 2, resource: { buffer: right, size: Math.max(16, k * m * 4) } },
          { binding: 3, resource: { buffer: out, size: Math.max(16, n * m * 4) } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(m / TS), Math.ceil(n / TS));
      pass.end();
      left = out;
      k = m;
    }
    const bytes = n * k * 4;
    const read = this.buffer("read", bytes, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    enc.copyBufferToBuffer(left, 0, read, 0, bytes);
    dev.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ, 0, bytes);
    const c = new Float32Array(read.getMappedRange(0, bytes)).slice();
    read.unmap();
    return c;
  }

  /** `C = A · B` (A n×k, B k×m, row-major). Float32Array inputs skip the conversion. */
  multiply(a: ArrayLike<number>, b: ArrayLike<number>, n: number, k: number, m: number): Promise<Float32Array> {
    return this.chain([a, b], [[n, k], [k, m]]);
  }

  /** Release the pooled device buffers (the instance stays usable). */
  release(): void {
    for (const b of this.pool.values()) b.destroy();
    this.pool.clear();
  }
}
