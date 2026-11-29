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
  for (const n of ["wasm-bindgen", "wasm-bindgen-shared", "js-sys", "futures-core", "futures-task", "futures-util", "pin-project-lite", "slab", "once_cell", "cfg-if", "topolab-memory-phase", "topolab-musl-math", "topolab-ot", "ot-wasm"]) {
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

// The Rust standard library of wasm32-unknown-unknown takes f64::exp, exp_m1,
// ln and powf from the libm in its compiler_builtins: FreeBSD's fdlibm
// routines, whose Sun Microsystems notices must be preserved. Each routine is
// recognised in the shipped binary by coefficients of its polynomial.
test("every Sun fdlibm routine in the wasm has its notice", () => {
  const wasm = readFileSync(fileURLToPath(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));
  const holds = (bits) => {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(bits);
    return wasm.includes(b);
  };
  const sun2004 = "Copyright (C) 2004 by Sun Microsystems, Inc. All rights reserved.\n\nPermission to use, copy, modify, and distribute this\nsoftware is freely granted, provided that this notice\nis preserved.";
  const sun1993 = (unit) => `Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.\n\nDeveloped at ${unit}, a Sun Microsystems, Inc. business.\nPermission to use, copy, modify, and distribute this\nsoftware is freely granted, provided that this notice\nis preserved.`;
  const routines = [
    { name: "exp (e_exp.c)", bits: [0x3e66376972bea4d0n, 0x3fc555555555553en], notice: sun2004, label: "`exp` (`e_exp.c`)" },
    { name: "expm1 (s_expm1.c)", bits: [0xbfa11111111110f4n, 0xbe8afdb76e09c32dn], notice: sun1993("SunPro"), label: "`expm1` (`s_expm1.c`)" },
    { name: "pow (e_pow.c)", bits: [0x3feec709dc3a03fdn, 0x3fca7e284a454eefn], notice: sun2004, label: "`pow` (`e_pow.c`)" },
    { name: "log (e_log.c)", bits: [0x3fe5555555555593n, 0x3fc2f112df3e5244n], notice: sun1993("SunSoft"), label: "`log` (`e_log.c`)" },
  ];
  const present = routines.filter((r) => r.bits.every(holds));
  // exp, expm1, pow and log are all linked today; a build without one of them passes as well
  assert.ok(present.length > 0, "no fdlibm routine recognised: update the coefficients");
  for (const r of present) {
    assert.ok(notices.includes(r.notice), `${r.name} is in the wasm: THIRD_PARTY_LICENSES.md must carry its notice`);
    assert.ok(notices.includes(r.label), `${r.name} is in the wasm: THIRD_PARTY_LICENSES.md must name it`);
  }
  assert.match(notices, /libm 0\.2\.16's `LICENSE\.txt`/);
  assert.match(notices, /Copyright © 1993,2004 Sun Microsystems or/);
});
