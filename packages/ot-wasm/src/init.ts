/** Loading of the wasm module, shared by the CPU functions (index.ts) and GpuMatmul's CPU path. */
import init from "../pkg/ot_wasm.js";

let ready: Promise<void> | null = null;

/** Initialise the wasm module once. Pass a `WebAssembly.Module`/bytes/URL to override the default locator. */
export function initOt(moduleOrPath?: Parameters<typeof init>[0]): Promise<void> {
  if (!ready) ready = init(moduleOrPath === undefined ? undefined : moduleOrPath).then(() => undefined);
  return ready;
}
