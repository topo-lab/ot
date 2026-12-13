// A Node user's program: load the module as the README documents (load()
// without a source, which reads the packaged binary from the file), run every
// export, unload and load again from the bytes of the "./ot.wasm" export, from
// its file: URL and from a compiled WebAssembly.Module. Prints one JSON line
// for the runner.
import { readFile } from "node:fs/promises";
import { emd, isLoaded, load, unload, version } from "@topolab/ot";
import type { LoadSource } from "@topolab/ot";
import { check, runCpu, retryAfterWrongModule } from "./shared.js";
import { runGpu } from "./gpu.js";

// A Node project without the DOM lib has no WebAssembly global in its types
// (@types/node does not declare it); this is what such a user writes.
declare const WebAssembly: { compile(bytes: Uint8Array): Promise<object> };

const manifest: unknown = JSON.parse(await readFile(new URL(import.meta.resolve("@topolab/ot/package.json")), "utf8"));
check(typeof manifest === "object" && manifest !== null && "version" in manifest && typeof manifest.version === "string", "package.json has a version");
const expectedVersion = manifest.version;

check(!isLoaded(), "not loaded before load()");
let before = "";
try {
  emd([1], [1], [0]);
} catch (e) {
  before = e instanceof Error ? e.message : String(e);
}
check(before.includes("await load() first"), `a call before load() throws: ${before}`);

const loads: string[] = [];
await load();
loads.push("load()");
const cpu = runCpu(expectedVersion);
const gpu = await runGpu();

unload();
check(!isLoaded(), "unload()");
const wasmUrl = new URL(import.meta.resolve("@topolab/ot/ot.wasm"));
const bytes = await readFile(wasmUrl);
await retryAfterWrongModule(bytes, expectedVersion);
const source: LoadSource = bytes;
await load(source);
check(isLoaded() && version() === expectedVersion, "load(bytes) after unload()");
loads.push("load(bytes)");
unload();
await load(wasmUrl);
check(isLoaded() && version() === expectedVersion, "load(file: URL) after unload()");
loads.push("load(file: URL)");
unload();
await load(await WebAssembly.compile(bytes));
check(isLoaded() && version() === expectedVersion, "load(WebAssembly.Module) after unload()");
loads.push("load(WebAssembly.Module)");
unload();

console.log(JSON.stringify({ runtime: `node ${process.version}`, version: expectedVersion, loads, cpu, gpu }));
