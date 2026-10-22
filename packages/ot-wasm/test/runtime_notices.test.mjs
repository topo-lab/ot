// THIRD_PARTY_LICENSES.md ships in the npm package. It must carry the notice of
// every crate that is compiled into the wasm, and the generated part must match
// what `cargo metadata` says today.
import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const notices = readFileSync(`${ROOT}THIRD_PARTY_LICENSES.md`, "utf8");
const haveCargo = (() => {
  try { execFileSync("cargo", ["--version"], { stdio: "ignore" }); return true; } catch { return false; }
})();
const opts = { skip: haveCargo ? false : "cargo is not installed" };

test("the generated runtime notices are up to date", opts, async () => {
  const { section, current } = await import(`${ROOT}scripts/runtime_notices.mjs`);
  assert.equal(current(notices), section());
});

test("every crate compiled into the wasm has its name, version and licence text", opts, async () => {
  const { compiledCrates } = await import(`${ROOT}scripts/runtime_notices.mjs`);
  const { linked } = compiledCrates();
  const names = linked.map((c) => c.name);
  for (const n of ["wasm-bindgen", "wasm-bindgen-shared", "js-sys", "futures-core", "futures-task", "futures-util", "pin-project-lite", "slab", "once_cell", "cfg-if", "memory-phase", "musl-math", "ot-core", "ot-wasm"]) {
    assert.ok(names.includes(n), `${n} is compiled in`);
  }
  for (const c of linked.filter((c) => !c.local)) assert.ok(notices.includes(`| ${c.name} | ${c.version} |`), `${c.name} ${c.version} is listed`);
  // Copyright lines that no earlier notice file carried.
  assert.match(notices, /Copyright \(c\) 2019 Carl Lerche/);
  assert.match(notices, /Copyright \(c\) 2014 Alex Crichton/);
  assert.match(notices, /Copyright \(c\) 2016 Alex Crichton/);
});

test("the Unicode-3.0 notice and the Rust standard library parts are present", () => {
  assert.match(notices, /Unicode-3\.0/);
  assert.match(notices, /UNICODE LICENSE V3/);
  assert.match(notices, /dlmalloc/);
  assert.match(notices, /Copyright \(c\) 2016 Amanieu d'Antras/);
  assert.match(notices, /compiler_builtins/);
});

test("the notice file describes the real dependency set", () => {
  assert.doesNotMatch(notices, /depends on no\s+crate but/);
  assert.match(notices, /memory-phase/);
});
