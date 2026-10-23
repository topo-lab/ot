// The WebGPU exports, GpuSinkhorn (root) and GpuMatmul / GpuMatrix
// (./experimental), as a user calls them. It names no WebGPU type itself, so it
// type-checks for a Node user as well; browser.ts passes an explicit device.
// Without a WebGPU adapter (Node, or a browser without one) `create` rejects,
// as documented, and the report says the GPU paths were not run.
import { GpuSinkhorn, pointCloud } from "@topolab/ot-wasm";
import type { GpuSinkhornOptions, GpuSinkhornProblem, GpuSinkhornResult } from "@topolab/ot-wasm";
import { GpuMatmul, GpuMatrix } from "@topolab/ot-wasm/experimental";
import type { GpuMatmulOptions } from "@topolab/ot-wasm/experimental";
import { at, check, near } from "./shared.js";

export type GpuReport =
  | { ran: true; sinkhornCost: number; sinkhornConverged: boolean; matmulGpu: number[]; matmulWasm: number[]; resident: number[] }
  | { ran: false; reason: string };

/** The README's GPU problem: the quick start's point clouds. */
export const problem: GpuSinkhornProblem = {
  x: pointCloud([[0, 0], [1, 0], [0, 1]]),
  y: pointCloud([[1, 1], [2, 0], [0, 2]]),
  a: [1 / 3, 1 / 3, 1 / 3],
  b: new Float64Array([1 / 3, 1 / 3, 1 / 3]), // a Float32Array of 1/3 sums to 1 + 3e-8, not equal mass within 1e-9
};

const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

/** Solve the README problem on `solver` and multiply small matrices on `gpu` / `cpu`. */
export async function exercise(solver: GpuSinkhorn, gpu: GpuMatmul, cpu: GpuMatmul): Promise<GpuReport> {
  const opts: GpuSinkhornOptions = { reg: 0.1, tol: 1e-5, maxIter: 5000, checkEvery: 10, levelSweeps: 5, epsilonScaling: 0.5, omega: 1 };
  const r: GpuSinkhornResult = await solver.solve(problem, opts);
  check(r.f instanceof Float32Array && r.g.length === 3 && r.timeMs >= 0, "GpuSinkhorn result shape");
  check(r.converged, "GpuSinkhorn converged");
  // the f64 CPU solver gives 1.3334 (shared.ts); the parity gate allows 2e-3 relative
  near(r.cost, 1.3334, 2e-3 * 1.3334, "GpuSinkhorn cost");
  near(r.mass, 1, 1e-4, "GpuSinkhorn mass");

  // [[1, 2], [3, 4]] · [[5, 6], [7, 8]] = [[19, 22], [43, 50]]
  const A = [1, 2, 3, 4], B = [5, 6, 7, 8], AB = [19, 22, 43, 50];
  const onGpu = Array.from(await gpu.multiply(A, B, 2, 2, 2));
  const inWasm = Array.from(await cpu.multiply(new Float32Array(A), B, 2, 2, 2));
  const chained = Array.from(await gpu.chain([A, B, [1, 0, 0, 1]], [[2, 2], [2, 2], [2, 2]]));
  check(JSON.stringify(onGpu) === JSON.stringify(AB), `GPU product ${onGpu}`);
  check(JSON.stringify(inWasm) === JSON.stringify(AB), `wasm product ${inWasm}`);
  check(JSON.stringify(chained) === JSON.stringify(AB), `chain ${chained}`);

  const ma: GpuMatrix = gpu.upload(A, 2, 2);
  const mb: GpuMatrix = gpu.upload(B, 2, 2);
  check(ma instanceof GpuMatrix && ma.rows === 2 && ma.cols === 2, "upload gives a GpuMatrix");
  let resident: number[];
  try {
    const mc = gpu.product(ma, mb);
    check(mc.rows === 2 && mc.cols === 2, "product shape");
    await gpu.sync();
    resident = Array.from(await gpu.read(mc));
    mc.dispose();
  } finally {
    ma.dispose();
    mb.dispose();
  }
  check(JSON.stringify(resident) === JSON.stringify(AB), `resident product ${resident}`);
  check(at(resident, 3, "resident") === 50, "C[1][1]");
  return { ran: true, sinkhornCost: r.cost, sinkhornConverged: r.converged, matmulGpu: onGpu, matmulWasm: inWasm, resident };
}

/** Create the solvers on the default adapter, or report why that is not possible here. */
export async function runGpu(): Promise<GpuReport> {
  if (!GpuSinkhorn.available) {
    // navigator.gpu does not exist: create() rejects with the documented Error
    const sinkhornWhy = await GpuSinkhorn.create().then(() => "created", message);
    const matmulOpts: GpuMatmulOptions = { cpuMaxFlops: Infinity };
    const matmulWhy = await GpuMatmul.create(undefined, matmulOpts).then(() => "created", message);
    check(sinkhornWhy === "WebGPU adapter not available", `GpuSinkhorn.create without WebGPU: ${sinkhornWhy}`);
    check(matmulWhy === "WebGPU adapter not available", `GpuMatmul.create without WebGPU: ${matmulWhy}`);
    return { ran: false, reason: "no WebGPU here (GpuSinkhorn.available is false): GPU exports type-checked only" };
  }
  let solver: GpuSinkhorn;
  try {
    solver = await GpuSinkhorn.create();
  } catch (e) {
    return { ran: false, reason: `GpuSinkhorn.create: ${message(e)}` };
  }
  const gpu = await GpuMatmul.create(undefined, { cpuMaxFlops: 0 });
  const cpu = await GpuMatmul.create(gpu.device, { cpuMaxFlops: Infinity });
  try {
    return await exercise(solver, gpu, cpu);
  } finally {
    cpu.dispose();
    gpu.dispose();
  }
}
