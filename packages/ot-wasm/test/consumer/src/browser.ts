// A browser app built by a bundler (Vite): load() with no argument, as the
// README documents, so the bundler has to emit the wasm that the
// package's code locates with new URL(…, import.meta.url). It also imports the
// "./ot.wasm" export as an asset URL and checks that it is the same binary.
// With WebGPU it passes an explicit device and uses `using` for GpuMatmul.
// The page POSTs its report (or the error) to /result.
import { GpuSinkhorn, isLoaded, load, unload } from "@topolab/ot";
import { GpuMatmul } from "@topolab/ot/experimental";
import manifest from "@topolab/ot/package.json";
import wasmUrl from "@topolab/ot/ot.wasm?url";
import { check, runCpu, retryAfterWrongModule } from "./shared.js";
import { exercise, runGpu } from "./gpu.js";
import type { GpuReport } from "./gpu.js";

async function explicitDevice(): Promise<GpuReport> {
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return { ran: false, reason: "navigator.gpu has no adapter" };
  const device: GPUDevice = await adapter.requestDevice();
  try {
    const solver = await GpuSinkhorn.create(device);
    using gpu = await GpuMatmul.create(device, { cpuMaxFlops: 0 });
    using cpu = await GpuMatmul.create(device, { cpuMaxFlops: Infinity });
    check(gpu.device === device && cpu.device === device, "GpuMatmul runs on the given device");
    const report = await exercise(solver, gpu, cpu);
    // Device handles belong to the GPU owner. Dispose the old handle
    // explicitly. Unloading Wasm alone does not release device buffers.
    const old = gpu.upload([2], 1, 1);
    const saved = await gpu.read(old);
    old.dispose();
    unload();
    await load();
    using next = gpu.upload([3], 1, 1);
    const stale = await gpu.read(old).then(() => false, e => e instanceof RangeError && /disposed/.test(e.message));
    check(stale && saved[0] === 2 && (await gpu.read(next))[0] === 3, "handle after disposal and reload");
    return report;
  } finally {
    device.destroy();
  }
}

async function main(): Promise<unknown> {
  await load();
  check(isLoaded(), "load() in the browser");
  const asset = new Uint8Array(await (await fetch(wasmUrl)).arrayBuffer());
  check(WebAssembly.validate(asset), `${wasmUrl} is a wasm module`);
  const cpu = runCpu(manifest.version);
  const gpu = await runGpu();
  const device = GpuSinkhorn.available ? await explicitDevice() : gpu;
  await retryAfterWrongModule(asset, manifest.version);
  return { runtime: navigator.userAgent, version: manifest.version, wasmUrl, wasmBytes: asset.length, cpu, gpu, device };
}

const post = (body: unknown): Promise<Response> => fetch("/result", { method: "POST", body: JSON.stringify(body) });
main().then(
  (report) => post({ ok: true, report }),
  (e: unknown) => post({ ok: false, error: e instanceof Error ? `${e.name}: ${e.message}` : String(e) }),
);
