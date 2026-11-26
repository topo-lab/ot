// The TypeScript implementations of randomDirections and emdVerify of
// @topolab/ot 0.2.0 (src/index.ts at a7df03e, 2026-10-15), kept as a
// differential oracle for the Rust code that replaced them. Type annotations
// are removed; nothing else changed except that randomDirections takes the
// logarithm as a parameter (default Math.log, the original), so the oracle
// can also run with fdlibm's log as written (./fdlibm_log.mjs) on hosts
// whose Math.log differs from it (arm64 V8), and that emdVerify's marginal
// conditions are relative to the total mass Σa, as in ot-core's
// certificate. Test code only: not in src/, not in the npm package.
import { kind, num, options, sized, u32, vec } from "../../dist/src/check.js";

/** Whether every entry is finite. */
const allFinite = (v) => {
  for (let i = 0; i < v.length; i++) if (!Number.isFinite(v[i])) return false;
  return true;
};

/** The total of valid weights (finite, non-negative, positive finite total), else NaN. */
const weightTotal = (w) => {
  let s = 0;
  for (let i = 0; i < w.length; i++) {
    if (!(w[i] >= 0) || !Number.isFinite(w[i])) return NaN;
    s += w[i];
  }
  return s > 0 && Number.isFinite(s) ? s : NaN;
};

/** An array-like of numbers (a field of the result under test). */
const arrayLike = (v) => Array.isArray(v) || (ArrayBuffer.isView(v) && !(v instanceof DataView));

/**
 * Check the LP-duality certificate of an {@link emd} result, in TypeScript,
 * without running the solver's code.
 *
 * With `b' = b · Σa/Σb`, the plan's marginals `r`, `c`, reduced costs
 * `R_ij = M_ij − u_i − v_j` (evaluated with error-free sums),
 * `S = Σ P_ij |M_ij|`, `G = Σ P_ij |R_ij|` and
 * `V = Σ min(r_i, c_j) · max(0, −R_ij − tol·|M_ij|)`, the certificate holds
 * when the shapes match, `M`, `plan`, `u`, `v` and `cost` are finite,
 * `|r_i − a_i| < tol·Σa`, `|c_j − b'_j| < tol·Σa`, `P ≥ 0`,
 * `|⟨P, M⟩ − cost| ≤ tol·S` and `G + V ≤ tol·S`. Then every plan `Q` with
 * the marginals of `P` has `⟨P, M⟩ ≤ ⟨Q, M⟩ + tol·(S + ⟨Q, |M|⟩)`.
 *
 * The problem is checked as by {@link emd}: weights that are not finite and
 * non-negative with a positive finite total, masses that differ by more
 * than a relative 1e-9, and a `tol` that is not finite and non-negative
 * throw a `RangeError`. A defect of `result`'s values (a non-finite entry,
 * a wrong length, a negative plan entry) is a violation, never an exception.
 */
export function emdVerify(a, b, M, result, opts) {
  vec(a, "a");
  vec(b, "b");
  vec(M, "M");
  const o = options(opts, "opts", "emdVerify", ["tol"]);
  const tol = o.tol === undefined ? 1e-9 : num(o.tol, "tol");
  if (!(tol >= 0) || !Number.isFinite(tol)) throw new RangeError(`tol must be finite and non-negative, got ${tol}`);
  if (result === null || typeof result !== "object") throw new TypeError(`result must be an emd result, got ${kind(result)}`);
  for (const f of ["plan", "u", "v"])
    if (!arrayLike(result[f])) throw new TypeError(`result.${f} must be an array of numbers, got ${kind(result[f])}`);
  num(result.cost, "result.cost");
  const sa = weightTotal(a), sb = weightTotal(b);
  if (!(sa > 0)) throw new RangeError("a: weights must be finite and non-negative with a positive finite total");
  if (!(sb > 0)) throw new RangeError("b: weights must be finite and non-negative with a positive finite total");
  // ot_core::util::MASS_TOL, independent of the certificate's `tol`
  if (Math.abs(sa - sb) > 1e-9 * Math.max(sa, sb, 1e-300)) throw new RangeError(`balanced OT needs equal mass: sum(a)=${sa}, sum(b)=${sb}`);
  const n = a.length, m = b.length;
  sized(M.length, n * m, "M", "length a.length · b.length");
  if (!allFinite(M)) throw new RangeError("M: cost matrix must be finite");
  const reason = violation(a, b, M, result, tol, sa, sa / sb);
  return { ok: reason === "", reason };
}

/** The first violated condition of the certificate (`""` when it holds); a pure TypeScript re-statement of `ot_core::emd::verify`. */
function violation(a, b, M, r, tol, mass, scale) {
  const n = a.length, m = b.length;
  if (r.plan.length !== n * m) return `plan: expected length ${n * m}, got ${r.plan.length}`;
  if (r.u.length !== n) return `u: expected length ${n}, got ${r.u.length}`;
  if (r.v.length !== m) return `v: expected length ${m}, got ${r.v.length}`;
  if (!allFinite(r.plan)) return "plan contains a non-finite entry";
  if (!allFinite(r.u)) return "potential u contains a non-finite entry";
  if (!allFinite(r.v)) return "potential v contains a non-finite entry";
  if (!Number.isFinite(r.cost)) return `reported cost ${r.cost} is not finite`;
  const rows = new Float64Array(n), cols = new Float64Array(m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { rows[i] += r.plan[i * m + j]; cols[j] += r.plan[i * m + j]; }
  const mtol = tol > 0 ? Math.max(tol * mass, Number.MIN_VALUE) : 0;
  for (let i = 0; i < n; i++) if (!(Math.abs(rows[i] - a[i]) < mtol)) return `row marginal ${i}: ${rows[i]} vs ${a[i]}`;
  for (let j = 0; j < m; j++) {
    const target = b[j] * scale;
    if (!(Math.abs(cols[j] - target) < mtol)) return `column marginal ${j}: ${cols[j]} vs ${target}`;
  }
  let primal = 0, s = 0, g = 0, viol = 0, worst = 0, wi = 0, wj = 0, wrc = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    const p = r.plan[i * m + j], c = M[i * m + j];
    if (!(p >= 0)) return `negative plan entry at (${i},${j})`;
    // M − u − v as s2 + (e1 + e2) from two error-free sums (TwoSum)
    const s1 = c - r.u[i], t1 = s1 - c, e1 = (c - (s1 - t1)) + (-r.u[i] - t1);
    const s2 = s1 - r.v[j], t2 = s2 - s1, e2 = (s1 - (s2 - t2)) + (-r.v[j] - t2);
    const rc = s2 + (e1 + e2);
    primal += p * c;
    s += p * Math.abs(c);
    g += p * Math.abs(rc);
    const w = Math.min(rows[i], cols[j]) * (-rc - tol * Math.abs(c));
    if (w > 0) {
      viol += w;
      if (w > worst) { worst = w; wi = i; wj = j; wrc = rc; }
    }
  }
  if (!(Math.abs(primal - r.cost) <= tol * s)) return `reported cost ${r.cost} differs from <P,M> = ${primal}`;
  if (!(g + viol <= tol * s)) {
    const sums = `slackness ${g.toExponential()} + violations ${viol.toExponential()} > tol·S = ${(tol * s).toExponential()}`;
    return viol > g ? `dual infeasible at (${wi},${wj}): M − u − v = ${wrc.toExponential()}; ${sums}` : `duality gap: ${sums}`;
  }
  return "";
}

export function randomDirections(count, d, opts, log = Math.log) {
  u32(count, "count", 1);
  u32(d, "d", 1);
  const o = options(opts, "opts", "randomDirections", ["seed"]);
  const seed = o.seed === undefined ? 1 : num(o.seed, "seed");
  if (!Number.isSafeInteger(seed)) throw new RangeError(`seed must be a safe integer, got ${seed}`);
  if (count * d > 0x7fffffff) throw new RangeError(`count · d must be at most 2147483647, got ${count} · ${d}`);
  // The generator state lives in locals and its step is written out where it
  // is used: captured by a closure it would live on the heap, which measured
  // 3× slower.
  const st = new Int32Array(4);
  let sm = seed >>> 0;
  for (let i = 0; i < 4; i++) {
    sm = (sm + 0x9e3779b9) | 0;
    let z = Math.imul(sm ^ (sm >>> 16), 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    st[i] = z ^ (z >>> 16);
  }
  let s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
  if ((s0 | s1 | s2 | s3) === 0) s0 = 1;
  const out = new Float64Array(count * d);
  let x = 0, y = 0, q = 0, t = 0, r = 0;
  if (d <= 3) {
    for (let k = 0; k < count; k++) {
      do {
        t = Math.imul(s1, 5);
        r = Math.imul((t << 7) | (t >>> 25), 9);
        t = s1 << 9;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = (s3 << 11) | (s3 >>> 21);
        x = r * 4.656612873077393e-10;
        t = Math.imul(s1, 5);
        r = Math.imul((t << 7) | (t >>> 25), 9);
        t = s1 << 9;
        s2 ^= s0;
        s3 ^= s1;
        s1 ^= s2;
        s0 ^= s3;
        s2 ^= t;
        s3 = (s3 << 11) | (s3 >>> 21);
        y = r * 4.656612873077393e-10;
        q = x * x + y * y;
      } while (q >= 1 || q === 0);
      if (d === 3) {
        const h = 2 * Math.sqrt(1 - q);
        out[3 * k] = x * h;
        out[3 * k + 1] = y * h;
        out[3 * k + 2] = 1 - 2 * q;
      } else if (d === 2) {
        const w = 1 / Math.sqrt(q);
        out[2 * k] = x * w;
        out[2 * k + 1] = y * w;
      } else if (d === 1) {
        out[k] = x < 0 ? -1 : 1;
      }
    }
    return out;
  }
  let spare = 0, haveSpare = false;
  for (let k = 0; k < count; k++) {
    const base = k * d;
    let n2 = 0;
    for (let c = 0; c < d; c++) {
      let z;
      if (haveSpare) {
        z = spare;
        haveSpare = false;
      } else {
        do {
          t = Math.imul(s1, 5);
          r = Math.imul((t << 7) | (t >>> 25), 9);
          t = s1 << 9;
          s2 ^= s0;
          s3 ^= s1;
          s1 ^= s2;
          s0 ^= s3;
          s2 ^= t;
          s3 = (s3 << 11) | (s3 >>> 21);
          x = r * 4.656612873077393e-10;
          t = Math.imul(s1, 5);
          r = Math.imul((t << 7) | (t >>> 25), 9);
          t = s1 << 9;
          s2 ^= s0;
          s3 ^= s1;
          s1 ^= s2;
          s0 ^= s3;
          s2 ^= t;
          s3 = (s3 << 11) | (s3 >>> 21);
          y = r * 4.656612873077393e-10;
          q = x * x + y * y;
        } while (q >= 1 || q === 0);
        const f = Math.sqrt((-2 * log(q)) / q);
        z = x * f;
        spare = y * f;
        haveSpare = true;
      }
      out[base + c] = z;
      n2 += z * z;
    }
    const w = 1 / Math.sqrt(n2);
    for (let c = 0; c < d; c++) out[base + c] *= w;
  }
  return out;
}
