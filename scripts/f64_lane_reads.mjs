// Rewrites every `f64x2.extract_lane k` of a WebAssembly module into
// `i64x2.extract_lane k` followed by `f64.reinterpret_i64`.
//
// Why: Rosetta for Linux (Docker Desktop's linux/amd64 containers and other
// Linux VMs on Apple silicon) mis-executes two x86-64 patterns that V8 emits
// for `f64x2.extract_lane`: a scalar floating-point instruction (addsd,
// mulsd, ...) that reads a register last written by `movhlps`/`vmovhlps`
// (V8's lane-1 read) or by a VEX vector load (`vmovdqu`, V8's v128 load and
// v128 fill, before a lane-0 read, which is no instruction) gets the value
// that register held before, the result of the scalar instruction that wrote
// it last. tda-wasm then computed wrong numbers without any error
// (research/rust-port-2026-10/30-rosetta-simd.md). macOS's Rosetta, x86-64
// hardware and arm64 are not affected.
//
// After the rewrite, V8 moves the lane through a general-purpose register
// (x86-64: vmovq/vpextrq to a GPR, then vmovq back; arm64: fmov/umov, then
// fmov), and Rosetta for Linux executes these correctly. Both forms are bit
// moves (no arithmetic, NaN payloads kept), so every result is the same, bit
// for bit, on every engine. f64x2.extract_lane is the only instruction
// through which a scalar f64 is read from a v128 register in this module
// (it has no f32x4.extract_lane; countLaneReads checks both).
//
// The walker decodes every instruction of every function body (the features
// scripts/build_wasm.sh enables: MVP, SIMD, bulk memory, reference types,
// sign extension, non-trapping float-to-int, multivalue) and stops with an
// error on an opcode it does not know, so an unexpected instruction can never
// be skipped over or mis-read as a lane read.

const F32X4_EXTRACT_LANE = 0x1f; // 0xfd 0x1f <lane>
const I64X2_EXTRACT_LANE = 0x1d; // 0xfd 0x1d <lane>
const F64X2_EXTRACT_LANE = 0x21; // 0xfd 0x21 <lane>
const F64_REINTERPRET_I64 = 0xbf;

class Reader {
  constructor(bytes, pos, end) {
    this.b = bytes;
    this.pos = pos;
    this.end = end;
  }
  byte() {
    if (this.pos >= this.end) throw new Error(`f64_lane_reads: read past the end at byte ${this.pos}`);
    return this.b[this.pos++];
  }
  // Unsigned LEB128, at most 32 bits.
  u32() {
    let result = 0;
    let shift = 0;
    for (let i = 0; i < 5; i++) {
      const byte = this.byte();
      result += (byte & 0x7f) * 2 ** shift;
      if ((byte & 0x80) === 0) return result;
      shift += 7;
    }
    throw new Error(`f64_lane_reads: u32 LEB128 longer than 5 bytes at byte ${this.pos}`);
  }
  // A LEB128 of at most maxBytes bytes, skipped.
  skipLeb(maxBytes) {
    for (let i = 0; i < maxBytes; i++) if ((this.byte() & 0x80) === 0) return;
    throw new Error(`f64_lane_reads: LEB128 longer than ${maxBytes} bytes at byte ${this.pos}`);
  }
  skip(n) {
    if (this.pos + n > this.end) throw new Error(`f64_lane_reads: read past the end at byte ${this.pos}`);
    this.pos += n;
  }
}

function writeU32(out, value) {
  do {
    let byte = value & 0x7f;
    value = Math.floor(value / 128);
    if (value !== 0) byte |= 0x80;
    out.push(byte);
  } while (value !== 0);
}

// i32, i64, f32, f64, v128, funcref, externref.
const VALTYPES = new Set([0x7f, 0x7e, 0x7d, 0x7c, 0x7b, 0x70, 0x6f]);

function memarg(r) {
  const align = r.u32();
  if (align & 0x40) r.u32(); // memory index (multi-memory)
  r.u32(); // offset
}

// Decodes the instruction at r.pos. For a SIMD extract or replace lane it
// returns { op, at } (op the SIMD opcode, at the lane byte's position);
// otherwise null.
function instruction(r) {
  const op = r.byte();
  if (op <= 0x01 || op === 0x05 || op === 0x0b || op === 0x0f || op === 0x1a || op === 0x1b) return null;
  if (op >= 0x02 && op <= 0x04) { // block, loop, if: block type
    const t = r.b[r.pos];
    if (t === 0x40 || VALTYPES.has(t)) r.skip(1);
    else r.skipLeb(5); // s33 type index
    return null;
  }
  // br, br_if, call, return_call, ref.func, local.*, global.*, table.get/set
  if (op === 0x0c || op === 0x0d || op === 0x10 || op === 0x12 || op === 0xd2 || (op >= 0x20 && op <= 0x26)) {
    r.u32();
    return null;
  }
  if (op === 0x0e) { // br_table
    const n = r.u32();
    for (let i = 0; i <= n; i++) r.u32();
    return null;
  }
  if (op === 0x11 || op === 0x13) { // call_indirect, return_call_indirect
    r.u32();
    r.u32();
    return null;
  }
  if (op === 0x1c) { // select t*
    const n = r.u32();
    for (let i = 0; i < n; i++) {
      if (!VALTYPES.has(r.byte())) throw new Error(`f64_lane_reads: select type at byte ${r.pos - 1}`);
    }
    return null;
  }
  if (op >= 0x28 && op <= 0x3e) { memarg(r); return null; } // loads, stores
  if (op === 0x3f || op === 0x40) { r.u32(); return null; } // memory.size, memory.grow
  if (op === 0x41) { r.skipLeb(5); return null; } // i32.const
  if (op === 0x42) { r.skipLeb(10); return null; } // i64.const
  if (op === 0x43) { r.skip(4); return null; } // f32.const
  if (op === 0x44) { r.skip(8); return null; } // f64.const
  if (op >= 0x45 && op <= 0xc4) return null; // numeric, sign extension
  if (op === 0xd0) { // ref.null
    if (!VALTYPES.has(r.byte())) throw new Error(`f64_lane_reads: ref.null type at byte ${r.pos - 1}`);
    return null;
  }
  if (op === 0xd1) return null; // ref.is_null
  if (op === 0xfc) {
    const sub = r.u32();
    if (sub <= 7) return null; // trunc_sat
    if (sub === 8 || sub === 10 || sub === 12 || sub === 14) { r.u32(); r.u32(); return null; } // memory.init/copy, table.init/copy
    if (sub === 9 || sub === 11 || sub === 13 || (sub >= 15 && sub <= 17)) { r.u32(); return null; }
    throw new Error(`f64_lane_reads: unknown opcode 0xfc ${sub} at byte ${r.pos}`);
  }
  if (op === 0xfd) {
    const sub = r.u32();
    if (sub <= 11 || sub === 92 || sub === 93) { memarg(r); return null; } // loads, stores, load_zero
    if (sub === 12 || sub === 13) { r.skip(16); return null; } // v128.const, i8x16.shuffle
    if (sub >= 21 && sub <= 34) { // extract_lane, replace_lane
      const at = r.pos;
      r.byte();
      return { op: sub, at };
    }
    if (sub >= 84 && sub <= 91) { memarg(r); r.skip(1); return null; } // load_lane, store_lane
    if (sub <= 255) return null; // the other SIMD opcodes have no immediate
    throw new Error(`f64_lane_reads: unknown opcode 0xfd ${sub} at byte ${r.pos}`);
  }
  throw new Error(`f64_lane_reads: unknown opcode 0x${op.toString(16)} at byte ${r.pos - 1}`);
}

// Calls visit({ op, at }) for each extract/replace lane of the body
// [start, end), which must decode to exactly its declared size.
function scanBody(bytes, start, end, visit) {
  const r = new Reader(bytes, start, end);
  const groups = r.u32();
  for (let i = 0; i < groups; i++) {
    r.u32();
    if (!VALTYPES.has(r.byte())) throw new Error(`f64_lane_reads: local type at byte ${r.pos - 1}`);
  }
  let last = -1;
  while (r.pos < end) {
    last = r.pos;
    const lane = instruction(r);
    if (lane) visit(lane);
  }
  if (r.pos !== end || last < 0 || bytes[last] !== 0x0b) {
    throw new Error(`f64_lane_reads: the function body at byte ${start} does not end with 'end' at its size`);
  }
}

function sections(bytes) {
  const magic = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
  if (bytes.length < 8 || magic.some((b, i) => bytes[i] !== b)) throw new Error('f64_lane_reads: not a WebAssembly 1.0 module');
  const out = [];
  const r = new Reader(bytes, 8, bytes.length);
  while (r.pos < bytes.length) {
    const start = r.pos;
    const id = r.byte();
    const size = r.u32();
    const body = r.pos;
    r.skip(size);
    out.push({ id, start, body, end: r.pos });
  }
  return out;
}

function functionBodies(bytes, code) {
  const r = new Reader(bytes, code.body, code.end);
  const n = r.u32();
  const bodies = [];
  for (let i = 0; i < n; i++) {
    const size = r.u32();
    bodies.push({ start: r.pos, end: r.pos + size });
    r.skip(size);
  }
  if (r.pos !== code.end) throw new Error('f64_lane_reads: the code section has bytes after its last body');
  return bodies;
}

/**
 * The lane reads of a module: `f64x2` and `f32x4` (floating-point lane reads
 * by lane) and `i64x2` (the rewritten form), and `functions`, the number of
 * function bodies decoded.
 */
export function countLaneReads(bytes) {
  const n = { f64x2: [0, 0], f32x4: [0, 0, 0, 0], i64x2: [0, 0], functions: 0 };
  for (const s of sections(bytes)) {
    if (s.id !== 10) continue;
    for (const f of functionBodies(bytes, s)) {
      n.functions++;
      scanBody(bytes, f.start, f.end, ({ op, at }) => {
        const lane = bytes[at];
        if (op === F64X2_EXTRACT_LANE) n.f64x2[lane]++;
        else if (op === F32X4_EXTRACT_LANE) n.f32x4[lane]++;
        else if (op === I64X2_EXTRACT_LANE) n.i64x2[lane]++;
      });
    }
  }
  return n;
}

/**
 * The module with every `f64x2.extract_lane k` replaced by
 * `i64x2.extract_lane k; f64.reinterpret_i64`, and how many were replaced.
 * Every other byte of the function bodies is kept; body and section sizes
 * are re-encoded; the other sections are copied.
 */
export function rewriteLaneReads(bytes) {
  const out = Array.from(bytes.subarray(0, 8));
  let count = 0;
  for (const s of sections(bytes)) {
    if (s.id !== 10) {
      for (let i = s.start; i < s.end; i++) out.push(bytes[i]);
      continue;
    }
    const content = [];
    const bodies = functionBodies(bytes, s);
    writeU32(content, bodies.length);
    for (const f of bodies) {
      const reads = [];
      scanBody(bytes, f.start, f.end, (lane) => { if (lane.op === F64X2_EXTRACT_LANE) reads.push(lane.at); });
      const body = [];
      let from = f.start;
      for (const at of reads) {
        // `0xfd 0x21` sits right before the lane byte when the opcode is one
        // LEB128 byte (0x21 < 0x80), as every encoder writes it.
        if (bytes[at - 2] !== 0xfd || bytes[at - 1] !== F64X2_EXTRACT_LANE) {
          throw new Error(`f64_lane_reads: f64x2.extract_lane with a padded opcode at byte ${at - 2}`);
        }
        for (let i = from; i < at - 1; i++) body.push(bytes[i]);
        body.push(I64X2_EXTRACT_LANE, bytes[at], F64_REINTERPRET_I64);
        from = at + 1;
      }
      for (let i = from; i < f.end; i++) body.push(bytes[i]);
      count += reads.length;
      writeU32(content, body.length);
      for (const b of body) content.push(b);
    }
    out.push(10);
    writeU32(out, content.length);
    for (const b of content) out.push(b);
  }
  return { bytes: Uint8Array.from(out), count };
}

// node scripts/f64_lane_reads.mjs rewrite <in.wasm> <out.wasm>
// node scripts/f64_lane_reads.mjs count <in.wasm>
// Run as a script, not imported: compared as real paths, since the module's
// URL has symlinks resolved (macOS's /var is /private/var) and argv[1] not.
async function isMain() {
  if (!process.argv[1]) return false;
  const { realpathSync } = await import('node:fs');
  const { fileURLToPath } = await import('node:url');
  try {
    return realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}
if (await isMain()) {
  const { readFileSync, writeFileSync } = await import('node:fs');
  const [cmd, input, output] = process.argv.slice(2);
  if (cmd === 'count' && input) {
    console.log(JSON.stringify(countLaneReads(new Uint8Array(readFileSync(input)))));
  } else if (cmd === 'rewrite' && input && output) {
    const bytes = new Uint8Array(readFileSync(input));
    const before = countLaneReads(bytes);
    const { bytes: rewritten, count } = rewriteLaneReads(bytes);
    const after = countLaneReads(rewritten);
    if (!WebAssembly.validate(rewritten)) throw new Error('f64_lane_reads: the rewritten module does not validate');
    if (after.f64x2.some((n) => n !== 0) || after.f32x4.some((n) => n !== 0)) throw new Error('f64_lane_reads: a floating-point lane read is left');
    if (count !== before.f64x2[0] + before.f64x2[1] || after.i64x2[0] !== before.i64x2[0] + before.f64x2[0]
      || after.i64x2[1] !== before.i64x2[1] + before.f64x2[1] || after.functions !== before.functions) {
      throw new Error('f64_lane_reads: the counts before and after the rewrite do not match');
    }
    writeFileSync(output, rewritten);
    console.log(`f64x2.extract_lane: ${before.f64x2[0]} lane-0 and ${before.f64x2[1]} lane-1 reads rewritten (${bytes.length} -> ${rewritten.length} bytes)`);
  } else {
    console.error('usage: f64_lane_reads.mjs count <in.wasm> | rewrite <in.wasm> <out.wasm>');
    process.exit(2);
  }
}
