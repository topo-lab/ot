/**
 * Loading and unloading the wasm module, shared by the CPU functions
 * (index.ts) and GpuMatmul's wasm path (gpu/matmul.ts).
 */
import init, { __ot_unload, __oom_on_recover } from "../pkg/ot_wasm.js";
import { typedName } from "./check.js";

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
 * a fetch `Response` (or a promise of one), the bytes (an `ArrayBuffer`, a
 * typed array or a `DataView`, from any realm), or a compiled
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

/**
 * Node's `process`, read off `globalThis` so that the package's types need
 * neither @types/node nor the DOM lib.
 */
const nodeProcess = (globalThis as { process?: { versions?: { node?: unknown }; getBuiltinModule?: (id: string) => unknown } }).process;
const isNode = typeof nodeProcess?.versions?.node === "string";

/** What {@link nodeReadFile} needs of `node:fs/promises`. */
type ReadFile = (path: URL) => Promise<Uint8Array>;

/**
 * Node's `readFile`, reached so that no bundler sees a dependency on
 * `node:fs`: a literal `import("node:fs/promises")` fails or warns in
 * browser bundles (esbuild, webpack 5, Vite), although this branch only runs
 * in Node. `process.getBuiltinModule` (Node 20.16 and 22.3 and later) needs
 * no import; the fallback builds the specifier at run time, which bundlers
 * leave alone.
 */
async function nodeReadFile(): Promise<ReadFile> {
  const get = nodeProcess?.getBuiltinModule;
  const fs = (typeof get === "function"
    ? get.call(nodeProcess, "node:fs/promises")
    : await import(/* @vite-ignore */ /* webpackIgnore: true */ ["node", "fs/promises"].join(":"))) as { readFile: ReadFile };
  return fs.readFile;
}

/**
 * The binary next to the compiled code (dist/src/load.js → pkg/), built at
 * run time: a literal `new URL("…", import.meta.url)` here would make
 * bundlers emit the binary a second time (the glue's own
 * `new URL("ot_wasm_bg.wasm", import.meta.url)` is the one they rewrite).
 */
const packagedWasm = (): URL => new URL(["..", "..", "pkg", "ot_wasm_bg.wasm"].join("/"), import.meta.url);

/** Whether `s` parses as an absolute URL. */
const isUrl = (s: string): boolean => {
  try {
    new URL(s);
    return true;
  } catch {
    return false;
  }
};

/**
 * The source as wasm-bindgen's loader takes it: the bytes of a `DataView`
 * as a `Uint8Array` over the same memory (`WebAssembly.instantiate` takes
 * typed arrays and `ArrayBuffer`s only); in Node, where `fetch` does not
 * read `file:` URLs, the bytes of a `file:` source (and of the packaged
 * binary when there is no source), and a `TypeError` for a string that is
 * not a URL (a file path); anything else as it is.
 */
async function resolveSource(source: LoadSource | undefined): Promise<LoadSource | undefined> {
  const s = await source;
  if (ArrayBuffer.isView(s) && typedName(s) === undefined) return new Uint8Array(s.buffer, s.byteOffset, s.byteLength);
  if (!isNode) return s;
  if (typeof s === "string" && !s.startsWith("file:") && !isUrl(s))
    throw new TypeError(
      `load: in Node a string source must be a URL, got "${s}"; pass a URL (for a file path, pathToFileURL(path) of node:url) or the module's bytes (for example from fs.readFile)`,
    );
  const url = s === undefined ? packagedWasm() : s instanceof URL ? s : typeof s === "string" && s.startsWith("file:") ? new URL(s) : undefined;
  if (url === undefined || url.protocol !== "file:") return s;
  return (await nodeReadFile())(url);
}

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

// The glue keeps this callback for the instance's lifetime. Define it
// outside load so its closure cannot retain a caller's source buffer.
function recovered(next: WebAssembly.Memory): void {
  memory = next;
  for (const reset of resets) reset();
}

/**
 * Load the module. Without `source` it is read from `ot.wasm` next to the
 * package's code (`@topolab/ot/ot.wasm`): from the file in Node, by
 * `fetch` in a browser, where bundlers that understand
 * `new URL(…, import.meta.url)` resolve it. In Node a `file:` URL (or its
 * string) is read from the file too; a file path is not a URL and rejects
 * with a `TypeError` (pass `pathToFileURL(path)` or the bytes).
 *
 * Calling `load` again while a load is in progress or done returns the same
 * promise and ignores `source`; a failed load is not kept, so a later call
 * can retry with a corrected source.
 */
export function load(source?: LoadSource): Promise<void> {
  if (!ready) {
    const mine = generation;
    const p = settled
      .then(() => resolveSource(source))
      .then((s) => init({ module_or_path: s }))
      .then(
        (w) => {
          if (mine !== generation) {
            // unload() ran while this load was in flight: it wins
            __ot_unload();
            throw new Error("@topolab/ot: unload() was called while load() was in progress");
          }
          memory = w.memory;
          __oom_on_recover(recovered);
        },
        (e: unknown) => {
          // wasm-bindgen caches exports before finalisation can throw.
          // The next load waits on settled, so it cannot own the glue yet.
          __ot_unload();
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
  throw new Error("@topolab/ot is not loaded: await load() first");
}
