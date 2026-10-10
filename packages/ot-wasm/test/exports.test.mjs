// Which entry point exports what, resolved through package.json "exports"
// (the package imports itself by name): the root carries the stable API, and
// the experimental matrix product comes from ot-wasm/experimental only.
import { test } from "node:test";
import assert from "node:assert/strict";

test("the root exports the stable API, not GpuMatmul or GpuMatrix", async () => {
  const root = await import("ot-wasm");
  for (const name of ["initOt", "emd", "sinkhorn", "diagramWasserstein", "GpuSinkhorn"]) {
    assert.equal(typeof root[name], "function", name);
  }
  for (const name of ["GpuMatmul", "GpuMatrix"]) assert.equal(name in root, false, name);
});

test("ot-wasm/experimental exports GpuMatmul and GpuMatrix, and nothing else", async () => {
  const experimental = await import("ot-wasm/experimental");
  assert.deepEqual(Object.keys(experimental).sort(), ["GpuMatmul", "GpuMatrix"]);
  assert.equal(typeof experimental.GpuMatmul.create, "function");
});
