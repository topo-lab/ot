// Tiled matrix product C = A · B on WebGPU (experimental; f32).
//
// Row-major A (n×k), B (k×m), C (n×m); each row is padded with zeros to a
// multiple of 4 floats (row strides lda, ldb, ldc), so every access is a vec4.
// A workgroup of 64 threads computes a 32×64 tile of C, each thread a 4×8
// block held in eight vec4 accumulators, while k advances in steps of 16
// through a 32×16 tile of A and a 16×64 tile of B staged in workgroup memory
// (A as vec4 along k, so one read gives a row four k-steps). The k-quad loop
// stays a loop: unrolled, it ran at half the speed.
//
// The six global loads of a k-step are all issued before the first store to
// workgroup memory (load-store pairs ran 2–40% slower).
//
// Measured on an Apple M2 Ultra (Chrome 154, Metal), kernel time alone:
// 8.0 TFLOP/s at n = 2048 and 8.4 at 4096, against 5.1–5.3 for the previous
// kernel (64×64 tile, 4×4 per thread, scalar loads). Slower on that GPU:
// 8×8 per thread or 128×128 tiles (register pressure), register prefetch of
// the next tile, two workgroup buffers, BK = 8 or 32, a grouped workgroup
// order, and A shared by subgroupShuffle instead of workgroup memory (2.5×
// slower); benchmarks/gpu_matmul/ has the numbers.
//
// f32 throughout, so the relative error grows like √k · 2⁻²⁴ of the largest
// |C| entry; the f64 CPU product (crates/ot-core/src/linalg.rs) stays the
// reference.

struct Dims {
  n : u32,
  k : u32,
  m : u32,
  lda : u32, // row strides in floats (multiples of 4)
  ldb : u32,
  ldc : u32,
};

@group(0) @binding(0) var<uniform> D : Dims;
@group(0) @binding(1) var<storage, read> A : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> B : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> C : array<vec4<f32>>;

var<workgroup> As : array<vec4<f32>, 128>; // 32 rows × 4 vec4 (16 k)
var<workgroup> Bs : array<vec4<f32>, 256>; // 16 k × 16 vec4 (64 columns)

@compute @workgroup_size(64)
fn matmul(@builtin(workgroup_id) wid : vec3<u32>,
          @builtin(local_invocation_index) lin : u32) {
  let tx = lin % 8u; // columns col0 + tx·8 .. +7
  let ty = lin / 8u; // rows row0 + ty·4 .. +3
  let row0 = wid.y * 32u;
  let col0 = wid.x * 64u;
  let tr = ty * 4u;
  // the k-loop runs over a step count read once from the uniform (with
  // `k0 < D.k` as its condition the kernel ran 6% slower on Metal)
  let steps = (D.k + 15u) / 16u;
  var c00 = vec4<f32>(0.0); var c01 = vec4<f32>(0.0);
  var c10 = vec4<f32>(0.0); var c11 = vec4<f32>(0.0);
  var c20 = vec4<f32>(0.0); var c21 = vec4<f32>(0.0);
  var c30 = vec4<f32>(0.0); var c31 = vec4<f32>(0.0);
  // this thread's share of a k-step's tiles: vec4 lin and lin + 64 of the
  // A tile (row v / 4, k-quad v % 4), vec4 lin + 64·e of the B tile (k-row
  // v / 16, column-quad v % 16); zero past the matrix
  var ra0 : vec4<f32>; var ra1 : vec4<f32>;
  var rb0 : vec4<f32>; var rb1 : vec4<f32>; var rb2 : vec4<f32>; var rb3 : vec4<f32>;
  for (var t = 0u; t < steps; t = t + 1u) {
    let k0 = t * 16u;
    { let v = lin; let r = row0 + v / 4u; let kk = k0 + (v % 4u) * 4u;
      var x = vec4<f32>(0.0); if (r < D.n && kk < D.k) { x = A[(r * D.lda + kk) / 4u]; } ra0 = x; }
    { let v = lin + 64u; let r = row0 + v / 4u; let kk = k0 + (v % 4u) * 4u;
      var x = vec4<f32>(0.0); if (r < D.n && kk < D.k) { x = A[(r * D.lda + kk) / 4u]; } ra1 = x; }
    { let v = lin; let kk = k0 + v / 16u; let c = col0 + (v % 16u) * 4u;
      var x = vec4<f32>(0.0); if (kk < D.k && c < D.m) { x = B[(kk * D.ldb + c) / 4u]; } rb0 = x; }
    { let v = lin + 64u; let kk = k0 + v / 16u; let c = col0 + (v % 16u) * 4u;
      var x = vec4<f32>(0.0); if (kk < D.k && c < D.m) { x = B[(kk * D.ldb + c) / 4u]; } rb1 = x; }
    { let v = lin + 128u; let kk = k0 + v / 16u; let c = col0 + (v % 16u) * 4u;
      var x = vec4<f32>(0.0); if (kk < D.k && c < D.m) { x = B[(kk * D.ldb + c) / 4u]; } rb2 = x; }
    { let v = lin + 192u; let kk = k0 + v / 16u; let c = col0 + (v % 16u) * 4u;
      var x = vec4<f32>(0.0); if (kk < D.k && c < D.m) { x = B[(kk * D.ldb + c) / 4u]; } rb3 = x; }
    As[lin] = ra0;
    As[lin + 64u] = ra1;
    Bs[lin] = rb0;
    Bs[lin + 64u] = rb1;
    Bs[lin + 128u] = rb2;
    Bs[lin + 192u] = rb3;
    workgroupBarrier();
    for (var q = 0u; q < 4u; q = q + 1u) {
      // k = k0 + 4q .. 4q+3: rows tr..tr+3 as vec4 along k, then B row by row
      let a0 = As[(tr + 0u) * 4u + q]; let a1 = As[(tr + 1u) * 4u + q];
      let a2 = As[(tr + 2u) * 4u + q]; let a3 = As[(tr + 3u) * 4u + q];
      { let b0 = Bs[(q * 4u + 0u) * 16u + tx * 2u]; let b1 = Bs[(q * 4u + 0u) * 16u + tx * 2u + 1u];
        c00 = c00 + a0.x * b0; c01 = c01 + a0.x * b1; c10 = c10 + a1.x * b0; c11 = c11 + a1.x * b1;
        c20 = c20 + a2.x * b0; c21 = c21 + a2.x * b1; c30 = c30 + a3.x * b0; c31 = c31 + a3.x * b1; }
      { let b0 = Bs[(q * 4u + 1u) * 16u + tx * 2u]; let b1 = Bs[(q * 4u + 1u) * 16u + tx * 2u + 1u];
        c00 = c00 + a0.y * b0; c01 = c01 + a0.y * b1; c10 = c10 + a1.y * b0; c11 = c11 + a1.y * b1;
        c20 = c20 + a2.y * b0; c21 = c21 + a2.y * b1; c30 = c30 + a3.y * b0; c31 = c31 + a3.y * b1; }
      { let b0 = Bs[(q * 4u + 2u) * 16u + tx * 2u]; let b1 = Bs[(q * 4u + 2u) * 16u + tx * 2u + 1u];
        c00 = c00 + a0.z * b0; c01 = c01 + a0.z * b1; c10 = c10 + a1.z * b0; c11 = c11 + a1.z * b1;
        c20 = c20 + a2.z * b0; c21 = c21 + a2.z * b1; c30 = c30 + a3.z * b0; c31 = c31 + a3.z * b1; }
      { let b0 = Bs[(q * 4u + 3u) * 16u + tx * 2u]; let b1 = Bs[(q * 4u + 3u) * 16u + tx * 2u + 1u];
        c00 = c00 + a0.w * b0; c01 = c01 + a0.w * b1; c10 = c10 + a1.w * b0; c11 = c11 + a1.w * b1;
        c20 = c20 + a2.w * b0; c21 = c21 + a2.w * b1; c30 = c30 + a3.w * b0; c31 = c31 + a3.w * b1; }
    }
    workgroupBarrier();
  }
  // Whole vec4 stores: the padding columns of C get A · (zero columns of B) = 0.
  let c = col0 + tx * 8u;
  { let r = row0 + tr + 0u; if (r < D.n) {
      if (c < D.m) { C[(r * D.ldc + c) / 4u] = c00; } if (c + 4u < D.m) { C[(r * D.ldc + c) / 4u + 1u] = c01; } } }
  { let r = row0 + tr + 1u; if (r < D.n) {
      if (c < D.m) { C[(r * D.ldc + c) / 4u] = c10; } if (c + 4u < D.m) { C[(r * D.ldc + c) / 4u + 1u] = c11; } } }
  { let r = row0 + tr + 2u; if (r < D.n) {
      if (c < D.m) { C[(r * D.ldc + c) / 4u] = c20; } if (c + 4u < D.m) { C[(r * D.ldc + c) / 4u + 1u] = c21; } } }
  { let r = row0 + tr + 3u; if (r < D.n) {
      if (c < D.m) { C[(r * D.ldc + c) / 4u] = c30; } if (c + 4u < D.m) { C[(r * D.ldc + c) / 4u + 1u] = c31; } } }
}
