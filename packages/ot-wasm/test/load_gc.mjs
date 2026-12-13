import { readFileSync } from "node:fs";
import { setImmediate } from "node:timers/promises";
import assert from "node:assert/strict";
import * as ot from "../dist/src/index.js";

const wasm = readFileSync(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
await ot.load();
const copy = ot.emd([1], [1], [2]).plan;
ot.unload();

async function useSource(mode) {
  const buffer = new ArrayBuffer(32 << 20);
  const view = new Uint8Array(buffer, 123, mode === "failure" ? 3 : wasm.length);
  if (mode !== "failure") view.set(wasm);
  if (mode === "cancel") {
    let release;
    const held = new Promise(resolve => { release = resolve; });
    const pending = ot.load(held);
    ot.unload();
    release(view);
    await assert.rejects(pending, /unload/);
  } else if (mode === "failure") {
    await assert.rejects(ot.load(view), WebAssembly.CompileError);
  } else {
    await ot.load(view);
    assert.equal(ot.emd([1], [1], [3]).cost, 3);
    if (mode === "unload") ot.unload();
  }
  return new WeakRef(buffer);
}

const source = await useSource(process.argv[2]);
for (let i = 0; i < 10; i++) {
  await setImmediate();
  global.gc();
}
assert.equal(source.deref()?.byteLength, undefined, "load retained the caller's backing buffer");
assert.deepEqual([...copy], [1]);
