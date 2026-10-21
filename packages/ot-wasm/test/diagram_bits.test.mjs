// diagramWasserstein of the compiled wasm gives the bits of @topolab/tda-wasm's
// diagramWasserstein on a grid of orders (1 to 3) and ground metrics (L1 to
// L-infinity): the distance bit for bit and the same matching. Every result
// calls pow (the final root at least). The fixture was recorded by scripts/record_diagram_bits.sh
// from tda-wasm's copy of ot-core's persistence.rs, whose pow is musl's (the
// libm of tda-wasm's Emscripten module); crates/ot-core/tests/diagram_bits.rs
// checks the same fixture natively.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as api from "../dist/src/index.js";

const wasm = await readFile(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url));
await api.load(wasm);
const fixture = JSON.parse(await readFile(new URL("../../../test/fixtures/diagram_wasserstein_bits.json", import.meta.url), "utf8"));
const num = (v) => (v === "inf" ? Infinity : v === "-inf" ? -Infinity : v);
const bits = (x) => new BigUint64Array(Float64Array.of(x).buffer)[0].toString(16).padStart(16, "0");

test("diagramWasserstein has tda-wasm's bits", () => {
  let compared = 0;
  let emscriptenPow = 0;
  const differ = [];
  for (const c of fixture.cases) {
    const x = c.x.map(num), y = c.y.map(num);
    for (const e of c.results) {
      const r = api.diagramWasserstein(x, y, { order: e.order, internalP: num(e.internal_p) });
      const sameMatching = r.matching.length === e.matching.length && r.matching.every((v, k) => v === e.matching[k]);
      if (bits(r.distance) !== e.bits || !sameMatching) {
        differ.push(`${c.name} (order ${e.order}, internalP ${e.internal_p}): ${bits(r.distance)} (${r.distance}) vs tda-wasm ${e.bits}${sameMatching ? "" : ", matching differs"}`);
      }
      compared++;
      if (e.emscripten_pow) emscriptenPow++;
    }
  }
  assert.ok(compared >= 1300, `${compared} results`);
  assert.equal(emscriptenPow, 7, "the seven calls where Emscripten's pow differs from compiler_builtins'");
  assert.deepEqual(differ, [], `${differ.length} of ${compared} results differ from tda-wasm's`);
});
