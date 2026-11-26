//! Stabilised Gibbs kernel shared by the scaling solvers (balanced,
//! symmetric and unbalanced Sinkhorn).
//!
//! Schmitzer 2019 (*Stabilized Sparse Scaling Algorithms for Entropy
//! Regularized Transport Problems*, SIAM J. Sci. Comput. 41(3),
//! arXiv:1610.06519, §3.1 and Alg. 2): with log potentials split as
//! `f = f̂ + ε ln u`, `g = ĝ + ε ln v`, the plan is
//!
//! ```text
//! P_ij = a_i u_i K̂_ij v_j b_j,    K̂_ij = exp((f̂_i + ĝ_j − C_ij)/ε)
//! ```
//!
//! and the log-domain updates become multiplicative updates of the scalings
//! `u, v` against the fixed matrix `K̂` (two mat-vecs, no `exp`). When a
//! scaling leaves `[1/τ, τ]` it is *absorbed* into its potential
//! (`f̂ ← f̂ + ε ln u`, `u ← 1`) and `K̂` is rebuilt, so the entries that matter
//! never under- or overflow. A row or column of `K̂` that vanishes (an
//! iterate far from the solution at small ε, without ε-scaling) is reported
//! to the caller, which then takes a log-domain step instead.
//!
//! The row update and the column product share one pass over `K̂`
//! ([`Kernel::fused`]): for each row `s_i = Σ_j K̂_ij w_j`, then the caller
//! turns `s_i` into a weight `α_i` and the pass accumulates
//! `t_j += α_i K̂_ij`. Rows are processed four at a time so the `t` loads and
//! stores are shared; the dot products keep eight lanes (see
//! [`crate::fastmath`]), so the order of every sum is fixed by the source.
//! (The solvers also call the platform `ln`, whose last bit can differ
//! between native targets and wasm.)

use crate::fastmath::{self, ExpK};
use crate::OtError;

/// Scalings are kept in `[1/τ, τ]`. Entries of `K̂` that underflow at build
/// time are below `e^-708`; with `u_i v_j ≤ τ² = 1e60` they would contribute
/// at most `1e-247` relative to the row, so nothing that matters is lost.
pub(crate) const TAU: f64 = 1e30;

/// Dense stabilised kernel `K̂` (n×m, row-major).
pub(crate) struct Kernel {
    k: Vec<f64>,
    n: usize,
    m: usize,
}

impl Kernel {
    pub(crate) fn new(n: usize, m: usize) -> Self {
        Self {
            k: memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64),
            n,
            m,
        }
    }

    /// `K̂_ij = exp((f_i + g_j − C_ij)/ε)`, saturating at `f64::MAX` instead
    /// of overflowing. Between zero-weight points (a point and itself
    /// included) far from the mass, the exponent can exceed ~709 at small
    /// ε; such an entry only ever multiplies a zero weight, and `0 · ∞`
    /// would make the row sums and the plan statistics NaN. An
    /// entry that meets a positive weight still overflows the sum or pushes
    /// a scaling out of `[1/τ, τ]`, as an infinite one did.
    pub(crate) fn build(&mut self, cost: &[f64], f: &[f64], g: &[f64], eps: f64, gi: &mut [f64]) {
        let (n, m) = (self.n, self.m);
        let inv = 1.0 / eps;
        for (x, &gj) in gi.iter_mut().zip(g) {
            *x = gj * inv;
        }
        let gi = &gi[..m];
        let ek = ExpK::saturating();
        for i in 0..n {
            let fi = f[i] * inv;
            let row = &cost[i * m..(i + 1) * m];
            let out = &mut self.k[i * m..(i + 1) * m];
            for ((o, &c), &gj) in out.iter_mut().zip(row).zip(gi) {
                *o = ek.exp(fi + gj - c * inv);
            }
        }
    }

    /// Halve ε without an exponential: with the scalings absorbed,
    /// `K̂'_ij = exp(2 (f̂_i + ε ln u_i + ĝ_j + ε ln v_j − C_ij)/ε) = (u_i K̂_ij v_j)²`.
    /// Rounding grows by a factor of two per call, so this is for warm-start
    /// levels only; the target level is always built with [`Kernel::build`].
    /// A saturated entry squares to `+∞`; if that gives a NaN row sum, the
    /// level takes a log-domain step and rebuilds.
    pub(crate) fn halve_eps(&mut self, u: &[f64], v: &[f64]) {
        let m = self.m;
        let v = &v[..m];
        for (row, &ui) in self.k.chunks_exact_mut(m).zip(u) {
            for (x, &vj) in row.iter_mut().zip(v) {
                let y = ui * *x * vj;
                *x = y * y;
            }
        }
    }

    #[inline]
    pub(crate) fn row(&self, i: usize) -> &[f64] {
        &self.k[i * self.m..(i + 1) * self.m]
    }

    /// One pass over `K̂`: `s_i = Σ_j K̂_ij w_j` for every row `i` in order,
    /// `α_i = row(i, s_i)`, and `t = Σ_i α_i K̂_i·`. Stops early and returns
    /// `false` as soon as `row` returns `None` (then `t` is incomplete).
    #[inline]
    pub(crate) fn fused(
        &self,
        w: &[f64],
        t: &mut [f64],
        mut row: impl FnMut(usize, f64) -> Option<f64>,
    ) -> bool {
        let (n, m) = (self.n, self.m);
        let t = &mut t[..m];
        for x in t.iter_mut() {
            *x = 0.0;
        }
        let mut i = 0;
        while i + 4 <= n {
            let (k0, k1, k2, k3) = (
                &self.row(i)[..m],
                &self.row(i + 1)[..m],
                &self.row(i + 2)[..m],
                &self.row(i + 3)[..m],
            );
            let s = [
                fastmath::dot(k0, w),
                fastmath::dot(k1, w),
                fastmath::dot(k2, w),
                fastmath::dot(k3, w),
            ];
            let mut al = [0.0; 4];
            for q in 0..4 {
                match row(i + q, s[q]) {
                    Some(x) => al[q] = x,
                    None => return false,
                }
            }
            for j in 0..m {
                t[j] += (k0[j] * al[0] + k1[j] * al[1]) + (k2[j] * al[2] + k3[j] * al[3]);
            }
            i += 4;
        }
        while i < n {
            let k0 = self.row(i);
            let Some(al) = row(i, fastmath::dot(k0, w)) else {
                return false;
            };
            for (tj, &kj) in t.iter_mut().zip(k0) {
                *tj += kj * al;
            }
            i += 1;
        }
        true
    }

    /// `s_i = Σ_j K̂_ij w_j` for every row, handed to `row(i, s_i)`; stops
    /// early and returns `false` as soon as `row` does.
    #[inline]
    pub(crate) fn rows(&self, w: &[f64], mut row: impl FnMut(usize, f64) -> bool) -> bool {
        for i in 0..self.n {
            if !row(i, fastmath::dot(self.row(i), w)) {
                return false;
            }
        }
        true
    }
}

/// `pot ← pot + ε ln(scale)`, `scale ← 1` (entries already equal to 1 are
/// left alone, so absorbing twice is harmless).
pub(crate) fn absorb(pot: &mut [f64], scale: &mut [f64], eps: f64) {
    for (p, s) in pot.iter_mut().zip(scale.iter_mut()) {
        if *s != 1.0 {
            *p += eps * s.ln();
            *s = 1.0;
        }
    }
}

/// Whether some scaling left `[1/τ, τ]` (NaN counts as out of range).
pub(crate) fn out_of_range(scale: &[f64]) -> bool {
    scale.iter().any(|&s| !(s < TAU && s > 1.0 / TAU))
}

/// With over-relaxed sweeps ([`crate::relax`]), ε-scaling's warm starts
/// usually only pay off when the cost spread is large against ε:
/// [`schedule_for`] skips them when `max C − min C ≤ SCALING_SPREAD · ε`.
/// Measured on the comparison inputs (uniform weights, squared distances in
/// the unit square, n = 1024–2048, tol 1e-6), relaxed sweeps from zero
/// against the scaled schedule: balanced 39 vs 81 sweeps at spread/ε ≈ 190,
/// 98 vs 164 at 940, 195 vs 191 at 1880, 445 vs 306 at 3760; KL-unbalanced
/// (ρ = 1) 34–40 vs 45 at 38.
///
/// The rule is a guess about the input, not a guarantee: a cold start at the
/// target ε can enter a phase in which the error falls only like `1/t`
/// (three points whose plan is close to a permutation, at ε = 0.05 for unit
/// cost gaps, run 10,000 sweeps without reaching tol 1e-9, while the
/// schedule converges in 29). So the skipped schedule comes back with the
/// single level, and balanced Sinkhorn switches to it when [`Progress`]
/// reports a stall.
pub(crate) const SCALING_SPREAD: f64 = 1500.0;

/// Sweeps per window of [`Progress`].
pub(crate) const PROGRESS_WINDOW: usize = 50;

/// Progress test of a target level started cold because [`schedule_for`]
/// skipped the ε schedule: the error must at least halve over every window
/// of [`PROGRESS_WINDOW`] sweeps. Linear convergence at a rate up to
/// `0.5^(1/50) ≈ 0.986` per sweep passes; a `1/t` phase fails by its third
/// window.
#[derive(Clone, Debug)]
pub(crate) struct Progress {
    sweeps: usize,
    window_start: f64,
}

impl Progress {
    pub(crate) fn new() -> Self {
        Self {
            sweeps: 0,
            window_start: f64::INFINITY,
        }
    }

    /// Record the error after one more sweep; true when a window just ended
    /// without halving it (a NaN error counts as no progress).
    pub(crate) fn stalled(&mut self, err: f64) -> bool {
        self.sweeps += 1;
        if self.sweeps % PROGRESS_WINDOW != 0 {
            return false;
        }
        let stalled = !(err <= 0.5 * self.window_start);
        self.window_start = err;
        stalled
    }
}

/// Most levels an ε schedule may have, the target level included. A ratio
/// so close to 1 that the schedule would need more is a configuration error
/// rather than a long run (with `1 − 1e-16` the schedule never ends).
pub(crate) const MAX_LEVELS: usize = 1024;

/// [`schedule`] for a solver whose iterations are over-relaxed (`relaxed`):
/// a single level at `reg` when the spread rule above applies, returned with
/// the schedule it replaces (`Some` only when that has more than one level),
/// which the solver runs instead when the single level stalls
/// ([`Progress`]). A ratio whose schedule would exceed [`MAX_LEVELS`] is
/// refused even then, so whether a ratio is accepted does not depend on the
/// costs' spread. One pass over `cost` gives both the spread and `max |C|`.
pub(crate) fn schedule_for(
    cost: &[f64],
    reg: f64,
    ratio: Option<f64>,
    relaxed: bool,
) -> Result<(Vec<f64>, Option<Vec<f64>>), OtError> {
    let Some(r) = ratio else {
        return Ok((vec![reg], None));
    };
    let (lo, hi) = crate::util::range(cost);
    let top = hi.max(-lo);
    let full = geometric(top, reg, r)?;
    if relaxed && hi - lo <= SCALING_SPREAD * reg {
        Ok((vec![reg], (full.len() > 1).then_some(full)))
    } else {
        Ok((full, None))
    }
}

/// The ε schedule shared by the scaling solvers: `max |C|` (or `reg` if
/// larger) decreasing geometrically by `ratio`, then `reg` itself, at most
/// [`MAX_LEVELS`] levels ([`schedule_too_long`]).
pub(crate) fn schedule(cost: &[f64], reg: f64, ratio: Option<f64>) -> Result<Vec<f64>, OtError> {
    match ratio {
        Some(r) => geometric(crate::util::max_abs(cost), reg, r),
        None => Ok(vec![reg]),
    }
}

/// The levels above `reg` from `top`, then `reg`.
fn geometric(top: f64, reg: f64, r: f64) -> Result<Vec<f64>, OtError> {
    let k = coarse_levels(top, reg, r)?;
    let mut s = memory_phase::capacity_vec!(k + 1, (k) as u64 + 1u64);
    let mut e = top.max(reg);
    for _ in 0..k {
        s.push(e);
        e *= r;
    }
    s.push(reg);
    Ok(s)
}

/// The refusal of a ratio `r` whose schedule would exceed [`MAX_LEVELS`].
pub(crate) fn schedule_too_long(r: f64) -> OtError {
    OtError::InvalidParameter {
        name: "epsilon_scaling",
        value: r,
        valid: "a ratio that reaches reg from the largest cost in at most 1024 ε levels \
                (use a smaller ratio, a larger reg, or no ε-scaling)",
    }
}

/// `reg` (ε) must be positive and finite: the check of every entropic
/// solver, and of a plan built from potentials.
pub fn check_reg(reg: f64) -> Result<(), OtError> {
    if !(reg > 0.0) || !reg.is_finite() {
        return Err(OtError::InvalidParameter {
            name: "reg",
            value: reg,
            valid: "positive and finite",
        });
    }
    Ok(())
}

/// An ε-scaling ratio must lie in (0, 1).
pub(crate) fn check_ratio(ratio: Option<f64>) -> Result<(), OtError> {
    match ratio {
        Some(r) if !(r > 0.0 && r < 1.0) => Err(OtError::InvalidParameter {
            name: "epsilon_scaling",
            value: r,
            valid: "in (0, 1)",
        }),
        _ => Ok(()),
    }
}

/// How many levels lie above `reg` on the way down from `top` by `r`
/// (`0 < r < 1`, checked by the callers), refusing more than
/// `MAX_LEVELS − 1` without building them.
fn coarse_levels(top: f64, reg: f64, r: f64) -> Result<usize, OtError> {
    let mut e = top.max(reg);
    let mut k = 0;
    while e > reg * (1.0 + 1e-12) {
        if k + 1 >= MAX_LEVELS {
            return Err(schedule_too_long(r));
        }
        k += 1;
        e *= r;
    }
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One closure type per entry point, so a single instantiation of each
    /// generic pass covers the complete and the early-stopped runs.
    fn fused_upto(k: &Kernel, w: &[f64], t: &mut [f64], seen: &mut [f64], stop: usize) -> bool {
        k.fused(w, t, |i, s| {
            seen[i] = s;
            (i != stop).then_some(1.0 / (1.0 + i as f64))
        })
    }

    fn rows_upto(k: &Kernel, w: &[f64], stop: usize) -> bool {
        k.rows(w, |i, _| i != stop)
    }

    #[test]
    fn fused_pass_matches_naive_products_for_every_row_count() {
        for n in 1..10 {
            let m = 7;
            let cost: Vec<f64> = (0..n * m).map(|e| ((e * 5) % 9) as f64 * 0.1).collect();
            let f: Vec<f64> = (0..n).map(|i| 0.01 * i as f64).collect();
            let g: Vec<f64> = (0..m).map(|j| -0.02 * j as f64).collect();
            let mut k = Kernel::new(n, m);
            let mut gi = vec![0.0; m];
            k.build(&cost, &f, &g, 0.5, &mut gi);
            let w: Vec<f64> = (0..m).map(|j| 1.0 + j as f64).collect();
            let mut t = vec![9.0; m];
            let mut s_seen = vec![0.0; n];
            assert!(fused_upto(&k, &w, &mut t, &mut s_seen, usize::MAX));
            for i in 0..n {
                let s: f64 = (0..m)
                    .map(|j| ((f[i] + g[j] - cost[i * m + j]) / 0.5).exp() * w[j])
                    .sum();
                assert!((s - s_seen[i]).abs() < 1e-13 * s, "row {i}");
            }
            for j in 0..m {
                let tj: f64 = (0..n).map(|i| k.row(i)[j] / (1.0 + i as f64)).sum();
                assert!((tj - t[j]).abs() < 1e-13 * tj);
            }
            // early stop, in the 4-row block and in the remainder
            assert!(!fused_upto(&k, &w, &mut t, &mut s_seen, n - 1));
            assert!(!rows_upto(&k, &w, n - 1));
            assert!(rows_upto(&k, &w, usize::MAX));
        }
    }

    #[test]
    fn absorb_range_and_schedule() {
        let mut pot = [1.0, 2.0];
        let mut sc = [1.0, std::f64::consts::E];
        absorb(&mut pot, &mut sc, 0.5);
        assert_eq!(sc, [1.0, 1.0]);
        assert_eq!(pot[0], 1.0);
        assert!((pot[1] - 2.5).abs() < 1e-15);
        assert!(!out_of_range(&[1.0, 1e29, 1e-29]));
        assert!(out_of_range(&[1.0, 2e30]));
        assert!(out_of_range(&[1e-31]));
        assert!(out_of_range(&[f64::NAN]));
        assert_eq!(
            schedule(&[4.0, -8.0], 1.0, Some(0.5)),
            Ok(vec![8.0, 4.0, 2.0, 1.0])
        );
        assert_eq!(schedule(&[4.0], 1.0, None), Ok(vec![1.0]));
        assert_eq!(schedule(&[0.5], 1.0, Some(0.5)), Ok(vec![1.0]));
        // over-relaxed solvers skip the warm starts unless the spread is large
        let c = [1.0, 1.0 + 3000.0 * 1e-3];
        // (and keep the skipped schedule for a stalled single level)
        let full = schedule(&c, 2e-3, Some(0.5)).unwrap();
        assert!(full.len() > 1);
        assert_eq!(
            schedule_for(&c, 2e-3, Some(0.5), true),
            Ok((vec![2e-3], Some(full.clone())))
        );
        assert_eq!(schedule_for(&c, 2e-3, Some(0.5), false), Ok((full, None)));
        assert_eq!(
            schedule_for(&c, 1e-3, Some(0.5), true),
            Ok((schedule(&c, 1e-3, Some(0.5)).unwrap(), None))
        );
        assert_eq!(schedule_for(&c, 1e-3, None, true), Ok((vec![1e-3], None)));
        // a schedule of one level has nothing to fall back to
        assert_eq!(
            schedule_for(&[0.5], 1.0, Some(0.5), true),
            Ok((vec![1.0], None))
        );
        // negative costs: the schedule starts at max |C|
        assert_eq!(
            schedule_for(&[-8.0, 4.0], 1.0, Some(0.5), false),
            Ok((vec![8.0, 4.0, 2.0, 1.0], None))
        );
        // at most MAX_LEVELS levels (1, 1/2, …, 2⁻¹⁰²² and then reg), whether
        // or not the schedule is used
        assert_eq!(
            schedule(&[1.0], 0.5f64.powi(1022), Some(0.5)).map(|s| s.len()),
            Ok(1023)
        );
        assert_eq!(
            schedule(&[1.0], 0.5f64.powi(1023), Some(0.5)).map(|s| s.len()),
            Ok(MAX_LEVELS)
        );
        let refused = Err(schedule_too_long(0.5));
        assert_eq!(schedule(&[2.0], 0.5f64.powi(1023), Some(0.5)), refused);
        let near_one = 1.0 - 1e-12;
        for relaxed in [false, true] {
            assert_eq!(
                schedule_for(&[0.0, 1.0], 0.1, Some(near_one), relaxed),
                Err(schedule_too_long(near_one))
            );
        }
    }

    #[test]
    fn progress_needs_the_error_halved_every_window() {
        let w = PROGRESS_WINDOW;
        // linear decay at 0.98 per sweep: 0.98^50 ≈ 0.36 per window
        let mut p = Progress::new();
        let mut e = 1.0;
        for _ in 0..10 * w {
            e *= 0.98;
            assert!(!p.stalled(e));
        }
        // 1/t decay: halved over the first window after the first, not after
        let mut p = Progress::new();
        let first = (1..=3 * w).position(|t| p.stalled(1.0 / t as f64));
        assert_eq!(first, Some(3 * w - 1));
        // NaN is no progress
        let mut p = Progress::new();
        for _ in 1..w {
            assert!(!p.stalled(f64::NAN));
        }
        assert!(p.stalled(f64::NAN));
    }
}
