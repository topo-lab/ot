import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

function arrayType(name) {
  const type = { F32: Float32Array, F64: Float64Array }[name];
  if (!type) throw new Error("unrecognised Wasm array type " + name);
  return type;
}

test("copy_helper_widths", async () => {
  const glue = await readFile(new URL("../pkg/ot_wasm.js", import.meta.url), "utf8");
  const helpers = [...glue.matchAll(/^function (passArray(\w+)ToWasm\d+)\(/gm)];
  assert.ok(helpers.length >= 2);
  assert.throws(() => arrayType("unknown"), /unrecognised/);
  // Expose only in this isolated module. Use caller-owned Wasm memory on
  // both sides of the copy so an overrun is observable without corrupting it.
  const code = glue + "\nexport { " + helpers.map(m => m[1]).join(", ") + " };";
  const raw = await import("data:text/javascript;base64," + Buffer.from(code).toString("base64"));
  const module = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
  const engine = raw.initSync({ module });
  for (const [, name, kind] of helpers) {
    const Type = arrayType(kind), width = Type.BYTES_PER_ELEMENT;
    const base = engine.oom_reserve(4, width) >>> 0;
    assert.ok(base > 0);
    const values = new Type(engine.memory.buffer, base, 4);
    values.fill(-17);
    const ptr = raw[name](Type.of(13, 29), (bytes, align) => {
      assert.deepEqual([bytes, align], [2 * width, width]);
      return base + width;
    });
    assert.equal(ptr, base + width);
    assert.deepEqual([...values], [-17, 13, 29, -17]);
    engine.__wbindgen_free(base, 4 * width, width);
  }
  raw.__ot_unload();
});
