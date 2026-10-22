// A small WebAssembly module with the two instruction patterns that Rosetta
// for Linux mis-executes when V8 compiles them for x86-64
// (described in CHANGELOG.md, 2026-10-17, "Every f64x2 lane read goes through an
// integer lane"):
//
//   dist2(p, q)  the squared distance of two 4D points, as LLVM vectorises
//                tda-core's: f64x2.sub, then lane 0 and lane 1 squared and
//                summed in coordinate order. V8 reads lane 1 with movhlps.
//   lane0(p)     a scalar product computed and stored, then lane 0 of a v128
//                loaded from p, plus 0. V8 loads the v128 with vmovdqu into
//                the register the scalar product was in.
//
// Run as written, both give wrong numbers on Rosetta for Linux under Liftoff
// (Docker Desktop, linux/amd64, Node 22 and 24); after
// scripts/f64_lane_reads.mjs rewrites the lane reads they are exact. The
// expected values are exact in binary floating point.
//
// Hand-encoded so that the module is readable here; probeModule() returns its
// bytes.

const i32 = 0x7f;
const f64 = 0x7c;
const v128 = 0x7b;

function uleb(n) {
  const out = [];
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}
const vec = (items) => [...uleb(items.length), ...items.flat()];
const section = (id, bytes) => [id, ...uleb(bytes.length), ...bytes];
const str = (s) => vec([...Buffer.from(s, 'utf8')].map((b) => [b]));
const f64const = (x) => [0x44, ...new Uint8Array(Float64Array.of(x).buffer)];

const localGet = (i) => [0x20, i];
const localSet = (i) => [0x21, i];
const v128Load = (offset) => [0xfd, 0x00, 4, ...uleb(offset)]; // align 2^4
const f64x2Sub = [0xfd, 0xf1, 0x01];
const lane = (k) => [0xfd, 0x21, k]; // f64x2.extract_lane k
const F64_ADD = 0xa0;
const F64_MUL = 0xa2;
const f64Store = (offset) => [0x39, 3, ...uleb(offset)];

// dist2(p i32, q i32) -> f64; locals: 2 d v128, 3 s f64.
function dist2Body() {
  const half = (offset, first) => [
    ...localGet(0), ...v128Load(offset), ...localGet(1), ...v128Load(offset), ...f64x2Sub, ...localSet(2),
    ...(first ? f64const(0) : localGet(3)),
    ...localGet(2), ...lane(0), ...localGet(2), ...lane(0), F64_MUL, F64_ADD, ...localSet(3),
    ...localGet(3), ...localGet(2), ...lane(1), ...localGet(2), ...lane(1), F64_MUL, F64_ADD, ...localSet(3),
  ];
  return [...vec([[1, v128], [1, f64]]), ...half(0, true), ...half(16, false), ...localGet(3), 0x0b];
}

// lane0(p i32) -> f64: stores 2 * 7 at p + 32, then returns lane 0 of the
// v128 at p, plus 0.
function lane0Body() {
  return [
    ...vec([]),
    ...localGet(0), ...f64const(2), ...f64const(7), F64_MUL, ...f64Store(32),
    ...localGet(0), ...v128Load(0), ...lane(0), ...f64const(0), F64_ADD,
    0x0b,
  ];
}

/** The probe module's bytes. */
export function probeModule() {
  const types = vec([
    [0x60, ...vec([[i32], [i32]]), ...vec([[f64]])], // (i32, i32) -> f64
    [0x60, ...vec([[i32]]), ...vec([[f64]])], // (i32) -> f64
  ]);
  const bodies = [dist2Body(), lane0Body()];
  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, types),
    ...section(3, vec([[0], [1]])),
    ...section(5, vec([[0x00, 1]])), // memory: 1 page
    ...section(7, vec([
      [...str('memory'), 0x02, 0],
      [...str('dist2'), 0x00, 0],
      [...str('lane0'), 0x00, 1],
    ])),
    ...section(10, vec(bodies.map((b) => [...uleb(b.length), ...b]))),
  ]);
}

/**
 * A module whose `copy0(p, q)` and `copy1(p, q)` store lane 0 and lane 1 of
 * the v128 at p to q (f64.store of f64x2.extract_lane), so that a lane's bits
 * are seen through memory, NaN payloads included.
 */
export function laneCopyModule() {
  const body = (k) => [...vec([]), ...localGet(1), ...localGet(0), ...v128Load(0), ...lane(k), ...f64Store(0), 0x0b];
  const bodies = [body(0), body(1)];
  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...section(1, vec([[0x60, ...vec([[i32], [i32]]), ...vec([])]])), // (i32, i32) -> ()
    ...section(3, vec([[0], [0]])),
    ...section(5, vec([[0x00, 1]])),
    ...section(7, vec([
      [...str('memory'), 0x02, 0],
      [...str('copy0'), 0x00, 0],
      [...str('copy1'), 0x00, 1],
    ])),
    ...section(10, vec(bodies.map((b) => [...uleb(b.length), ...b]))),
  ]);
}

/**
 * Runs the probe module given as bytes; returns each function's value and
 * the exact one: dist2 of (0, 0.625, 0.5, 0.875) and (0.125, 0.375, 1, 1) is
 * 0.125^2 + 0.25^2 + 0.5^2 + 0.125^2 = 0.34375; lane0 of (3, 5) is 3.
 * Each function runs a few times (the first calls run Liftoff's code).
 */
export async function runProbe(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  const mem = new Float64Array(e.memory.buffer);
  mem.set([0, 0.625, 0.5, 0.875], 0);
  mem.set([0.125, 0.375, 1, 1], 4);
  mem.set([3, 5], 8);
  const out = { dist2: [], lane0: [] };
  for (let i = 0; i < 3; i++) {
    out.dist2.push(e.dist2(0, 32));
    out.lane0.push(e.lane0(64));
  }
  return { got: out, want: { dist2: 0.34375, lane0: 3 } };
}
