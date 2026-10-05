// Tiled matrix product C = A · B on WebGPU (experimental; f32).
//
// Row-major A (n×k), B (k×m), C (n×m). A 16×16 workgroup computes a 64×64
// tile of C, each thread a 4×4 block held in registers, while k advances in
// steps of 16 through 64×16 and 16×64 tiles of A and B staged in workgroup
// memory (the classic shared-memory blocking; no subgroups). f32 throughout,
// so the relative error grows like √k · 2⁻²⁴ of the largest |C| entry; the
// f64 CPU product (crates/ot-core/src/linalg.rs) stays the reference.

struct Dims {
  n : u32,
  k : u32,
  m : u32,
  _pad : u32,
};

@group(0) @binding(0) var<uniform> D : Dims;
@group(0) @binding(1) var<storage, read> A : array<f32>;
@group(0) @binding(2) var<storage, read> B : array<f32>;
@group(0) @binding(3) var<storage, read_write> C : array<f32>;

const TS : u32 = 64u;
const TK : u32 = 16u;

var<workgroup> As : array<f32, 1024>; // 64 × 16
var<workgroup> Bs : array<f32, 1024>; // 16 × 64

@compute @workgroup_size(16, 16)
fn matmul(@builtin(workgroup_id) wid : vec3<u32>,
          @builtin(local_invocation_id) lid : vec3<u32>) {
  let row0 = wid.y * TS;
  let col0 = wid.x * TS;
  let tr = lid.y * 4u;
  let tc = lid.x * 4u;
  let lin = lid.y * 16u + lid.x;
  var acc : array<vec4<f32>, 4>;
  for (var i = 0u; i < 4u; i = i + 1u) { acc[i] = vec4<f32>(0.0); }
  for (var k0 = 0u; k0 < D.k; k0 = k0 + TK) {
    for (var e = 0u; e < 4u; e = e + 1u) {
      let idx = lin + e * 256u;
      let ar = row0 + idx / TK;
      let ac = k0 + idx % TK;
      var av = 0.0;
      if (ar < D.n && ac < D.k) { av = A[ar * D.k + ac]; }
      As[idx] = av;
      let br = k0 + idx / TS;
      let bc = col0 + idx % TS;
      var bv = 0.0;
      if (br < D.k && bc < D.m) { bv = B[br * D.m + bc]; }
      Bs[idx] = bv;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < TK; kk = kk + 1u) {
      let b = vec4<f32>(Bs[kk * TS + tc], Bs[kk * TS + tc + 1u], Bs[kk * TS + tc + 2u], Bs[kk * TS + tc + 3u]);
      for (var i = 0u; i < 4u; i = i + 1u) {
        acc[i] = acc[i] + As[(tr + i) * TK + kk] * b;
      }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i = i + 1u) {
    let r = row0 + tr + i;
    if (r < D.n) {
      for (var j = 0u; j < 4u; j = j + 1u) {
        let c = col0 + tc + j;
        if (c < D.m) { C[r * D.m + c] = acc[i][j]; }
      }
    }
  }
}
