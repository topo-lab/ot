/** Loading of the wasm module, shared by the CPU functions (index.ts) and GpuMatmul's CPU path. */
import init, { initSync } from "../pkg/ot_wasm.js";

let ready: Promise<void> | null = null;
/** The module's linear memory, kept by `initOt`. */
let memory: WebAssembly.Memory | undefined;

/**
 * Initialise the wasm module once. Pass a `WebAssembly.Module`/bytes/URL to override the default locator.
 *
 * A successful load is cached; a failed one is not, so a bad URL or a truncated download can be retried with a
 * corrected argument instead of leaving every later call rejected with the first error.
 */
export function initOt(moduleOrPath?: Parameters<typeof init>[0]): Promise<void> {
  if (!ready)
    ready = init(moduleOrPath === undefined ? undefined : moduleOrPath).then(
      (w) => {
        memory = w.memory;
      },
      (e: unknown) => {
        ready = null;
        throw e;
      },
    );
  return ready;
}

/** The linear memory; a module initialised through `pkg/ot_wasm.js` itself is found through `initSync`, which returns it. */
export const wasmMemory = (): WebAssembly.Memory => (memory ??= initSync({ module: undefined as never }).memory);
