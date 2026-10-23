/**
 * Loading and unloading the wasm module, shared by the CPU functions
 * (index.ts) and GpuMatmul's wasm path (gpu/matmul.ts).
 */
import init, { __ot_unload, __oom_on_recover } from "../pkg/ot_wasm.js";

/**
 * A compiled `WebAssembly.Module` where the environment's types declare one
 * (TypeScript's DOM lib), otherwise any object: written without DOM-only
 * names so that a Node project compiles without the DOM lib.
 */
type CompiledModule = typeof globalThis extends { WebAssembly: { Module: abstract new (...args: never[]) => infer M } }
  ? M & object
  : object;

/** The bytes of a module. */
type ModuleBytes = ArrayBuffer | ArrayBufferView;

/**
 * Where {@link load} reads the module from: a URL (or its string) or request,
 * a fetch `Response` (or a promise of one), the bytes, or a compiled
 * `WebAssembly.Module`.
 */
export type LoadSource =
  | string
  | Request
  | URL
  | Response
  | ModuleBytes
  | CompiledModule
  | Promise<string | Request | URL | Response | ModuleBytes | CompiledModule>;

/** The load in progress or done, `null` when none is. */
let ready: Promise<void> | null = null;
/** Settles when the last load started has settled: a new load waits for it, so two never instantiate at once. */
let settled: Promise<unknown> = Promise.resolve();
/** The instance's linear memory, `undefined` when no module is loaded. */
let memory: WebAssembly.Memory | undefined;
/** Incremented by every `unload()`, so a load it overtook drops its instance instead of keeping it. */
let generation = 0;
/** What other modules forget on `unload()` (views of the memory, scratch addresses). */
const resets: (() => void)[] = [];

/**
 * Load the module. Without `source` it is fetched from `ot.wasm` next to
 * the package's code (`@topolab/ot-wasm/ot.wasm`), which bundlers that
 * understand `new URL(…, import.meta.url)` resolve.
 *
 * Calling `load` again while a load is in progress or done returns the same
 * promise and ignores `source`; a failed load is not kept, so a later call
 * can retry with a corrected source.
 */
export function load(source?: LoadSource): Promise<void> {
  if (!ready) {
    const mine = generation;
    const p = settled
      .then(() => init({ module_or_path: source }))
      .then(
        (w) => {
          if (mine !== generation) {
            // unload() ran while this load was in flight: it wins
            __ot_unload();
            throw new Error("@topolab/ot-wasm: unload() was called while load() was in progress");
          }
          memory = w.memory;
          __oom_on_recover((next: WebAssembly.Memory) => {
            memory = next;
            for (const reset of resets) reset();
          });
        },
        (e: unknown) => {
          if (mine === generation) ready = null;
          throw e;
        },
      );
    ready = p;
    settled = p.catch(() => undefined);
  }
  return ready;
}

/**
 * Drop the module, so that its memory (which wasm never shrinks) can be
 * reclaimed once nothing else refers to it. Results already returned are
 * copies and stay valid. Functions that need the module throw until
 * {@link load} is called again; a load in progress rejects.
 */
export function unload(): void {
  generation++;
  ready = null;
  if (memory === undefined) return;
  memory = undefined;
  for (const r of resets) r();
  __ot_unload();
}

/** Whether the module is loaded (a {@link load} has resolved and no {@link unload} followed). */
export function isLoaded(): boolean {
  return memory !== undefined;
}

/** @internal The module's linear memory; throws when the module is not loaded. */
export function wasmMemory(): { readonly buffer: ArrayBuffer } {
  if (memory === undefined) notLoaded();
  return memory;
}

/** @internal Throw unless the module is loaded. */
export function need(): void {
  if (memory === undefined) notLoaded();
}

/** @internal Run `reset` on every `unload()`. */
export function onUnload(reset: () => void): void {
  resets.push(reset);
}

function notLoaded(): never {
  throw new Error("@topolab/ot-wasm is not loaded: await load() first");
}
