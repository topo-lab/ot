// A Node user's program: load the module as the README documents for Node (the
// bytes, read from the "./ot.wasm" export; `fetch` cannot read file: URLs), run
// every export, unload and load again from a compiled WebAssembly.Module.
// Prints one JSON line for the runner.
import { readFile } from "node:fs/promises";
import { emd, isLoaded, load, unload, version } from "@topolab/ot-wasm";
import type { LoadSource } from "@topolab/ot-wasm";
import { check, runCpu } from "./shared.js";
import { runGpu } from "./gpu.js";

// A Node project without the DOM lib has no WebAssembly global in its types
// (@types/node does not declare it); this is what such a user writes.
declare const WebAssembly: { compile(bytes: Uint8Array): Promise<object> };

const manifest: unknown = JSON.parse(await readFile(new URL(import.meta.resolve("@topolab/ot-wasm/package.json")), "utf8"));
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

const bytes = await readFile(new URL(import.meta.resolve("@topolab/ot-wasm/ot.wasm")));
const source: LoadSource = bytes;
await load(source);
const cpu = runCpu(expectedVersion);
const gpu = await runGpu();

unload();
check(!isLoaded(), "unload()");
await load(await WebAssembly.compile(bytes));
check(isLoaded() && version() === expectedVersion, "load(WebAssembly.Module) after unload()");
unload();

console.log(JSON.stringify({ runtime: `node ${process.version}`, version: expectedVersion, cpu, gpu }));
