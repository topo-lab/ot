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

  /** `A₁ · A₂ · … ` for row-major matrices with `shapes[i] = [rows, cols]`; intermediates stay on the device. */
  async chain(mats: ArrayLike<number>[], shapes: [number, number][]): Promise<Float32Array> {
    if (mats.length < 2 || mats.length !== shapes.length) throw new Error("GpuMatmul: need ≥ 2 matrices with shapes");
    for (let i = 0; i < mats.length; i++) {
      const [r, c] = shapes[i];
      if (!(r >= 1 && c >= 1) || mats[i].length !== r * c) throw new Error(`GpuMatmul: matrix ${i} is not ${r}×${c}`);
      if (i > 0 && shapes[i - 1][1] !== r) throw new Error(`GpuMatmul: inner dimensions differ at ${i}`);
    }
    const dev = this.device;
    const owned: GPUBuffer[] = [];
    try {
      const upload = (data: ArrayLike<number>) => {
        const buf = dev.createBuffer({ size: Math.max(16, data.length * 4), usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
        owned.push(buf);
        new Float32Array(buf.getMappedRange()).set(data);
        buf.unmap();
        return buf;
      };
      const enc = dev.createCommandEncoder();
      let left = upload(mats[0]);
      let [n, k] = shapes[0];
      for (let i = 1; i < mats.length; i++) {
        const m = shapes[i][1];
        const right = upload(mats[i]);
        const out = dev.createBuffer({ size: Math.max(16, n * m * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const dims = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        owned.push(out, dims);
        dev.queue.writeBuffer(dims, 0, new Uint32Array([n, k, m, 0]));
        const bg = dev.createBindGroup({
          layout: this.pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: dims } },
            { binding: 1, resource: { buffer: left } },
            { binding: 2, resource: { buffer: right } },
            { binding: 3, resource: { buffer: out } },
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
      const read = dev.createBuffer({ size: Math.max(16, n * k * 4), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      owned.push(read);
      enc.copyBufferToBuffer(left, 0, read, 0, n * k * 4);
      dev.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ, 0, n * k * 4);
      const c = new Float32Array(read.getMappedRange(0, n * k * 4)).slice();
      read.unmap();
      return c;
    } finally {
      for (const b of owned) b.destroy();
    }
  }

  /** `C = A · B` (A n×k, B k×m, row-major). */
  multiply(a: ArrayLike<number>, b: ArrayLike<number>, n: number, k: number, m: number): Promise<Float32Array> {
    return this.chain([a, b], [[n, k], [k, m]]);
  }
}
