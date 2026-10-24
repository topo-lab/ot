// Rosetta for Linux and the module's f64x2 lane reads.
//
// On Rosetta for Linux (Docker Desktop's linux/amd64 containers and other
// Linux VMs on Apple silicon) a scalar floating-point instruction that reads a
// register last written by movhlps/vmovhlps or by a VEX vector load (vmovdqu)
// gets the value the register held before. V8 emits those for
// f64x2.extract_lane (lane 1, and a lane-0 read of a loaded or reloaded v128).
// @topolab/tda-wasm computed wrong 4D Čech radii there without an error
// (tda-wasm's docs/DEVELOPMENT_HISTORY.md, 2026-10-17). ot-wasm's module had 191 such reads (96 lane
// 0, 95 lane 1) in Sinkhorn, unbalanced, barycenter, EMD, Gromov-Wasserstein
// and the cost code; no wrong value was observed from it under Rosetta for
// Linux (1,662 API cases compared bit for bit with arm64, Node 22 and 24,
// Liftoff and TurboFan), which depends on V8's register allocation, so there
// is no known-answer case here. scripts/build_wasm.sh rewrites every
// f64x2.extract_lane k into i64x2.extract_lane k; f64.reinterpret_i64
// (scripts/f64_lane_reads.mjs, copied from tda-wasm), which V8 moves through
// a general-purpose register: the same bits on every engine.
//
// This file checks: the shipped module has no floating-point lane read left;
// the rewrite keeps every bit (NaN payloads included) and its probe of both
// faults is exact after it. scripts/rosetta_check.sh runs the probe and this
// suite in a linux/amd64 container on demand.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { countLaneReads, rewriteLaneReads } from "../../../scripts/f64_lane_reads.mjs";
import { laneCopyModule, probeModule, runProbe } from "./fixtures/rosetta_probe.mjs";

const shipped = new Uint8Array(readFileSync(new URL("../pkg/ot_wasm_bg.wasm", import.meta.url)));

test("pkg/ot_wasm_bg.wasm reads no floating-point lane of a v128 (f64x2 and f32x4 extract_lane)", () => {
  const n = countLaneReads(shipped);
  assert.ok(n.functions > 0, "no function body decoded");
  assert.deepEqual(n.f64x2, [0, 0], `f64x2.extract_lane left (lane 0, lane 1): ${n.f64x2}`);
  assert.deepEqual(n.f32x4, [0, 0, 0, 0], `f32x4.extract_lane left: ${n.f32x4}`);
});

test("the rewrite of pkg/ot_wasm_bg.wasm is a fixed point (nothing left to rewrite)", () => {
  const { bytes, count } = rewriteLaneReads(shipped);
  assert.equal(count, 0);
  assert.deepEqual(bytes, shipped);
});

test("the rewrite turns each lane read into an integer lane read and a reinterpretation, and the probe is exact after it", async () => {
  const probe = probeModule();
  assert.deepEqual(countLaneReads(probe).f64x2, [5, 4]);
  const { bytes, count } = rewriteLaneReads(probe);
  assert.equal(count, 9);
  assert.ok(WebAssembly.validate(bytes));
  const after = countLaneReads(bytes);
  assert.deepEqual(after.f64x2, [0, 0]);
  assert.deepEqual(after.i64x2, [5, 4]);
  assert.equal(bytes.length, probe.length + count);
  const { got, want } = await runProbe(bytes);
  for (const v of got.dist2) assert.equal(v, want.dist2);
  for (const v of got.lane0) assert.equal(v, want.lane0);
});

test("the rewrite keeps every bit of a lane: NaN payloads, signed zeros, subnormals, infinities", async () => {
  const original = laneCopyModule();
  const rewritten = rewriteLaneReads(original).bytes;
  assert.deepEqual(countLaneReads(rewritten).f64x2, [0, 0]);
  const run = async (bytes) => {
    const { instance } = await WebAssembly.instantiate(bytes);
    const words = new BigUint64Array(instance.exports.memory.buffer);
    return (a, b) => {
      words[0] = a;
      words[1] = b;
      instance.exports.copy0(0, 16);
      instance.exports.copy1(0, 24);
      return [words[2], words[3]];
    };
  };
  const [a, b] = [await run(original), await run(rewritten)];
  const patterns = [
    0x0000000000000000n, 0x8000000000000000n, 0x0000000000000001n, 0x800fffffffffffffn,
    0x7ff0000000000000n, 0xfff0000000000000n, 0x7ff0000000000001n, 0x7ff8000000000000n,
    0xfff8000000000123n, 0x7ff4000000abcdefn, 0x3fd916be12cb4066n, 0xffffffffffffffffn,
  ];
  for (const x of patterns) {
    for (const y of patterns) {
      assert.deepEqual(b(x, y), [x, y], `rewritten ${x.toString(16)} ${y.toString(16)}`);
      assert.deepEqual(a(x, y), b(x, y));
    }
  }
});

test("the walker stops on an opcode it does not know rather than skip it", () => {
  const bad = probeModule().slice();
  bad[bad.length - 2] = 0xfe; // f64.add before the last `end` -> the threads prefix
  assert.throws(() => countLaneReads(bad), /f64_lane_reads: (unknown opcode|read past the end)/);
});
