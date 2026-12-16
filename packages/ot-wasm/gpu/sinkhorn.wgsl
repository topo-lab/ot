// Log-domain Sinkhorn half-step on WebGPU with the cost evaluated on the fly.
//
//   pot_out_i ← −ε · damp · LSE_j [ logw_in_j + (pot_in_j − |x_i − y_j|²)/ε ]
//
// `softmin`: RT = 64 threads cooperate on one output row (four rows per
// 256-thread workgroup). Each thread strides over the "in" side keeping an
// online (max, sum) log-sum-exp, and the RT partial pairs are merged by a
// tree reduction in workgroup memory, so a row costs n_in/RT sequential
// steps instead of n_in, and n_out/4 workgroups keep the GPU busy at
// moderate n. No subgroup operations are used, so it runs wherever WebGPU does (Safari
// included). No n×m buffer ever exists (KeOps / FlashSinkhorn [37](https://topolab.ai/ot/docs/references/#ye-et-al-2026)). The
// same kernel serves both half-steps: bind (X, Y, log b, g → f) for the row
// step and (Y, X, log a, f → g) for the column step.
//
// Points are stored as vec4<f32> (d ≤ 4, zero-padded) so the squared
// distance is a single dot(). Coordinates should be centred and scaled to
// O(1) by the caller; f32 limits ε/max|C| to ≳ 1e-4 (see
// https://topolab.ai/ot/docs/guides/sinkhorn-webgpu/#precision-and-input-limits).
//
// WGSL finite-math caveat: −1e30 is used as "minus infinity"; never −inf.

struct Params {
  n_out : u32,
  n_in  : u32,
  d     : u32,
  _pad0 : u32,
  eps   : f32,   // entropic regularisation at this level
  damp  : f32,   // ρ/(ρ+ε) for unbalanced KL, 1.0 for balanced
  omega : f32,   // over-relaxation (1.0 = plain Sinkhorn)
  _pad1 : f32,
};

@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read> pts_out  : array<vec4<f32>>; // n_out
@group(0) @binding(2) var<storage, read> pts_in   : array<vec4<f32>>; // n_in
@group(0) @binding(3) var<storage, read> logw_in  : array<f32>;       // n_in
@group(0) @binding(4) var<storage, read> pot_in   : array<f32>;       // n_in
@group(0) @binding(5) var<storage, read_write> pot_out : array<f32>;  // n_out
@group(0) @binding(6) var<storage, read_write> aux : array<f32>;      // 2*n_out
@group(0) @binding(7) var<storage, read> logw_out : array<f32>;       // n_out

const TILE : u32 = 256u;
const NEG_BIG : f32 = -1e30;
// Threads per output row in `softmin` (a power of two ≤ 256).
override RT : u32 = 64u;

var<workgroup> t_pts : array<vec4<f32>, 256>;
var<workgroup> t_val : array<f32, 256>;
var<workgroup> red_m : array<f32, 256>;
var<workgroup> red_s : array<f32, 256>;

// Sinkhorn half-step. aux[i] receives the *relative* row-marginal residual
// of the iterate before the update, |exp(f_old/ε + LSE) − 1| (multiply by
// the row weight on the host to get |P1 − a|_i); aux[n_out + i] receives the
// fixed-point residual |f_new − f_old| (the stopping rule for unbalanced OT,
// whose marginals are not prescribed). Large dispatches wrap into a second
// grid dimension (the group index is wid.x + wid.y · num_workgroups.x).
@compute @workgroup_size(256)
fn softmin(@builtin(workgroup_id) wid : vec3<u32>,
           @builtin(num_workgroups) nwg : vec3<u32>,
           @builtin(local_invocation_id) lid : vec3<u32>) {
  let lane = lid.x % RT;
  let i = (wid.x + wid.y * nwg.x) * (256u / RT) + lid.x / RT;
  let in_range = i < P.n_out;
  let inv = 1.0 / P.eps;
  var mx = NEG_BIG;
  var s = 0.0;
  if (in_range) {
    let x = pts_out[i];
    for (var j = lane; j < P.n_in; j = j + RT) {
      let dlt = x - pts_in[j];
      let z = (logw_in[j] + pot_in[j] * inv) - dot(dlt, dlt) * inv;
      if (z > mx) {
        s = s * exp(max(mx - z, -80.0)) + 1.0;
        mx = z;
      } else {
        s = s + exp(max(z - mx, -80.0));
      }
    }
  }
  red_m[lid.x] = mx;
  red_s[lid.x] = s;
  workgroupBarrier();
  for (var off = RT / 2u; off > 0u; off = off >> 1u) {
    if (lane < off) {
      let m1 = red_m[lid.x];
      let m2 = red_m[lid.x + off];
      let m = max(m1, m2);
      red_s[lid.x] = red_s[lid.x] * exp(max(m1 - m, -80.0)) + red_s[lid.x + off] * exp(max(m2 - m, -80.0));
      red_m[lid.x] = m;
    }
    workgroupBarrier();
  }
  if (in_range && lane == 0u) {
    let lse = red_m[lid.x] + log(red_s[lid.x]);
    let f_old = pot_out[i];
    let f_new = -P.eps * lse * P.damp;
    aux[i] = abs(exp(clamp(f_old * inv + lse, -80.0, 80.0)) - 1.0);
    aux[P.n_out + i] = abs(f_new - f_old);
    pot_out[i] = (1.0 - P.omega) * f_old + P.omega * f_new;
  }
}

// Per-row transport cost and mass of the current plan
//   P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε):
//   aux[i] = Σ_j P_ij C_ij,   aux[n_out + i] = Σ_j P_ij
// One row per thread; large dispatches wrap into a second grid dimension,
// as in `softmin`.
@compute @workgroup_size(256)
fn row_cost(@builtin(workgroup_id) wid : vec3<u32>,
            @builtin(num_workgroups) nwg : vec3<u32>,
            @builtin(local_invocation_id) lid : vec3<u32>) {
  let i = (wid.x + wid.y * nwg.x) * 256u + lid.x;
  let in_range = i < P.n_out;
  var x = vec4<f32>(0.0);
  var base = NEG_BIG;
  if (in_range) { x = pts_out[i]; base = logw_out[i] + pot_out[i] / P.eps; }
  let inv = 1.0 / P.eps;
  var cost = 0.0;
  var mass = 0.0;
  let ntiles = (P.n_in + TILE - 1u) / TILE;
  for (var t = 0u; t < ntiles; t = t + 1u) {
    let j = t * TILE + lid.x;
    if (j < P.n_in) {
      t_pts[lid.x] = pts_in[j];
      t_val[lid.x] = logw_in[j] + pot_in[j] * inv;
    } else {
      t_pts[lid.x] = vec4<f32>(0.0);
      t_val[lid.x] = NEG_BIG;
    }
    workgroupBarrier();
    let lim = min(TILE, P.n_in - t * TILE);
    for (var k = 0u; k < lim; k = k + 1u) {
      let dlt = x - t_pts[k];
      let c = dot(dlt, dlt);
      let p = exp(clamp(base + t_val[k] - c * inv, -80.0, 80.0));
      cost = cost + p * c;
      mass = mass + p;
    }
    workgroupBarrier();
  }
  if (in_range) {
    aux[i] = cost;
    aux[P.n_out + i] = mass;
  }
}
