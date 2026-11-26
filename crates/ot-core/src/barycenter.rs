//! Entropic Wasserstein barycenters on a fixed support.
//!
//! Given histograms `b_1..b_K` on a common support with cost `C` (n×n) and
//! weights `λ`, find `p = argmin Σ_k λ_k OT_ε(p, b_k)`. Solved by **iterative
//! Bregman projections** (Benamou, Carlier, Cuturi, Nenna, Peyré 2015, SISC
//! 37(2), arXiv:1412.5154, Prop. 2 / Alg. 1) on `K = exp(−C/ε)` (counting
//! reference measure, POT's convention):
//!
//! ```text
//! u_k ← b_k / (K v_k)               (row constraint of problem k)
//! log p ← Σ_k λ_k [ log v_k + log(Kᵀ u_k) ]   (KL projection onto equal column marginals)
//! v_k ← p / (Kᵀ u_k)
//! ```
//!
//! with the geometric-mean form used by POT's `bregman.barycenter`, and the
//! optional **debiasing** of Janati, Cuturi, Gramfort 2020 (ICML,
//! arXiv:2006.02575, Alg. 1) which removes the entropic shrinkage:
//! `p ← d ∘ Π_k (Kᵀu_k)^{λ_k}`, `d ← sqrt(d ∘ p / (K d))`.
//!
//! **Plain IBP: stabilised kernel scaling.** As in [`crate::sinkhorn`]
//! (Schmitzer 2019, arXiv:1610.06519, Alg. 2), problem `k` keeps its
//! potentials split as `F_k = F̂_k + ε ln u_k`, `G_k = Ĝ_k + ε ln v_k` on the
//! kernel `K̂_k = exp((F̂_k,i + Ĝ_k,j − C_ij)/ε)`; the updates above hold
//! verbatim for `u_k, v_k, K̂_k` (the stabilisers cancel in `u_i (K̂ v)_i` and
//! `v_j (K̂ᵀu)_j`). One fused pass over `K̂_k` per problem computes `K̂_k v_k`,
//! the new `u_k` and `K̂_kᵀ u_k` (`kernel::Kernel::fused`); no `exp`
//! per entry. All problems share `K` until one of them needs absorption
//! (a scaling leaves `[1/τ, τ]`): that problem then absorbs its scalings into
//! `F̂_k, Ĝ_k` and gets its own kernel. An iteration in which a kernel row or
//! column sum vanishes is redone in the log domain (the form below, which is
//! also the debiased solver), and every problem then continues on its own
//! rebuilt kernel. Same iterates as the log-domain form up to rounding.
//!
//! **Over-relaxation** (default, the private module `relax`): both half-steps take
//! `x ← x + ω (x* − x)` in log-scalings with the monotone safeguard; for the
//! `u`-step it is the per-row test of the balanced solver (target `b_k,i/s_i`),
//! for the `v`-step it is per column `j`, where the dual term
//! `−Σ_k λ_k e^{G_k,j/ε} (Kᵀu_k)_j` (subject to `Σ_k λ_k G_k,j = 0`, which the
//! relaxed step preserves) must not decrease:
//! `Σ_k λ_k q_k (e^{ω y_k} − 1) ≤ 0` with `q_k = v_k,j (K̂ᵀu_k)_j`,
//! `y_k = ln(p_j/q_k)`. Writing `q_k = p e^{−y_k}` and using `Σ_k λ_k y_k = 0`,
//! that sum is `p [(ω²/2 − ω) Σλy² + ((ω−1)³ + 1)/6 Σλy³ + …]`, negative for
//! `ω ≤ 1.9` and `max |y_k| < 0.1`, so it is only evaluated outside that band.
//! Same fixed point and stopping rule (below).
//!
//! **Stopping.** `‖p_new − p‖₁ ≤ tol` alone does not make the iterate a
//! solution, so it is checked independently whenever the step passes (and
//! after the last iteration): the couplings `diag(u_k) K̂_k diag(v_k)` must
//! have row marginals within `tol` of `b_k` and column marginals within `tol`
//! of `p` (exact after a plain `v`-step, not after a relaxed one), and for
//! debiasing the self-coupling `diag(d) K diag(d)` must have marginals within
//! `tol` of `p`. [`BarycenterResult::change`] and
//! [`BarycenterResult::residual`] report both quantities; `converged` means
//! both met `tol`. Plain IBP reads the row marginals off the next
//! iteration's `u`-pass (`u_i (K̂ v)_i` before `u` moves) and the column
//! marginals off the `v`-step, so the test costs no pass over the kernels; an
//! iterate that passes is returned without that next iteration. On the size
//! sweep's inputs (n = 8–1024, k = 4, ε = 0.002, its calibrated `tol`) the
//! residual was 1.5 to 730 times the histogram change when the change alone
//! first met `tol`, so the certified stop takes 4–17 iterations more than the
//! step test alone (the histogram then moves by 7e-8 to 8e-7 in L¹).
//!
//! **Debiased status (experimental).** On 1-D fixtures with ε ≳ 0.05·diam²
//! the debiased fixed-point iteration drifts for > 10⁵ iterations, both here
//! and in POT's `barycenter_debiased` (checked 2026-09-15 with `stopThr=0`:
//! POT's output still moves by 2e-2 between 20k and 60k iterations). So there
//! is no general accuracy claim for `debiased = true`. The 2026-10-04 study
//! adds 15 accepted, independently converged POT comparisons on smooth small
//! 1-D supports at ε = 0.01 and 0.05; two unresolved reference cases remain
//! recorded (`scripts/generate_experimental_oracles.py`,
//! `test/fixtures/experimental.json`). Consult `converged` and the
//! diagnostics; broader stability remains experimental.

use crate::fastmath::{self, ExpK};
use crate::kernel::{self, Kernel, TAU};
use crate::relax::{self, Relax};
use crate::util::{check_balanced, check_cost, check_tolerance, check_weights, max_abs, safe_ln};
use crate::OtError;

/// Options for the barycenter solver.
#[derive(Clone, Debug)]
pub struct BarycenterOptions {
    /// Entropic regularisation ε > 0.
    pub reg: f64,
    /// Maximum IBP iterations (at least 1).
    pub max_iter: usize,
    /// Stop when `‖p_new − p‖₁ ≤ tol` and every coupling's marginals are
    /// within `tol` (L¹) of `b_k` and `p` (see the module notes).
    pub tol: f64,
    /// Debiased barycenter (Janati et al. 2020). **Experimental.** Off = plain IBP (POT-compatible, under the 1e-7 oracle); `true` is not under that claim.
    pub debiased: bool,
    /// Plain IBP: over-relax both half-steps (monotone safeguard, adaptive ω;
    /// see the private module `relax`). Same fixed point and stopping rule. Default `true`.
    pub overrelaxation: bool,
}

impl Default for BarycenterOptions {
    fn default() -> Self {
        Self {
            reg: 0.1,
            max_iter: 10_000,
            tol: 1e-10,
            debiased: false,
            overrelaxation: true,
        }
    }
}

/// Result of the barycenter solver.
#[derive(Clone, Debug)]
pub struct BarycenterResult {
    /// The barycenter histogram (length n, sums to the common mass): the
    /// last iterate, a solution only when `converged`.
    pub barycenter: Vec<f64>,
    /// Iterations used.
    pub iterations: usize,
    /// Whether `change` and `residual` both met `tol`.
    pub converged: bool,
    /// L¹ change `‖p_new − p‖₁` of the last iteration; `∞` after a single one.
    pub change: f64,
    /// Largest L¹ marginal residual of the couplings at the returned iterate
    /// (rows against `b_k`, columns against `p`, and for debiasing the
    /// self-coupling against `p`); evaluated whenever `change` met `tol` and
    /// after the last iteration.
    pub residual: f64,
}

/// Compute the entropic barycenter of `k` histograms (`hists` is `k × n`
/// row-major) on a support with cost `cost` (n×n), with weights `weights`
/// (length k, normalised internally).
pub fn barycenter(
    hists: &[f64],
    n: usize,
    cost: &[f64],
    weights: &[f64],
    opts: &BarycenterOptions,
) -> Result<BarycenterResult, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(11);
    if n == 0 {
        return Err(OtError::Empty("support"));
    }
    if hists.len() % n != 0 || hists.is_empty() {
        return Err(OtError::Shape {
            expected: n as u64,
            got: hists.len(),
            what: "hists",
        });
    }
    let k = hists.len() / n;
    if weights.len() != k {
        return Err(OtError::Shape {
            expected: k as u64,
            got: weights.len(),
            what: "weights",
        });
    }
    let sw = check_weights(weights, "weights")?;
    check_cost(cost, n, n)?;
    if !(opts.reg > 0.0) || !opts.reg.is_finite() {
        return Err(OtError::InvalidParameter("reg", opts.reg));
    }
    check_tolerance(opts.tol)?;
    // With no iteration there is no iterate to return (it would be NaN).
    if opts.max_iter == 0 {
        return Err(OtError::InvalidParameter("max_iter", 0.0));
    }
    let lam: Vec<f64> = memory_phase::capacity_collect!(weights.iter().map(|w| w / sw));
    // The histograms must carry one mass: the barycenter has it, and the
    // couplings cannot match histograms of different masses to one `p`.
    let mass = check_weights(&hists[..n], "hists")?;
    for kk in 0..k {
        check_balanced(mass, check_weights(&hists[kk * n..(kk + 1) * n], "hists")?)?;
    }
    // The kernels and their logarithms are built from `C/ε` and `1/ε`.
    if !(max_abs(cost).max(1.0) / opts.reg).is_finite() {
        return Err(OtError::InvalidParameter("reg_numerical_range", opts.reg));
    }
    let mut p = memory_phase::capacity_repeat!(f64::NAN, n, (n) as u64);
    let mut iters = 0;
    let mut converged = false;
    let mut change = f64::INFINITY;
    let mut residual = f64::INFINITY;
    if opts.debiased {
        let mut s = LogIbp::new(hists, n, cost, &lam, opts.reg);
        while iters < opts.max_iter {
            s.iterate(true);
            iters += 1;
            change = p_step(&mut p, &s.log_p);
            if change <= opts.tol || iters == opts.max_iter {
                residual = s.residual(hists, &p);
                if change <= opts.tol && residual <= opts.tol {
                    converged = true;
                    break;
                }
            }
        }
    } else {
        let mut s = KernelIbp::new(hists, n, cost, &lam, opts.reg);
        let mut relax = opts.overrelaxation.then(Relax::new);
        while iters < opts.max_iter {
            let omega = relax.as_ref().map_or(1.0, Relax::omega);
            // The `u`-pass of the next iteration measures the rows of the
            // iterate in `p` (its columns were measured by its `v`-step).
            if let Some(rows) = s.start(omega) {
                if change <= opts.tol {
                    residual = max_or_nan(rows, s.col_err());
                    if residual <= opts.tol {
                        converged = true;
                        break;
                    }
                }
                s.finish(omega);
            }
            iters += 1;
            change = p_step(&mut p, &s.log_p);
            if let Some(r) = relax.as_mut() {
                r.observe(change);
            }
        }
        if !converged {
            // the budget ran out: the last iterate's residual, by one pass
            residual = s.residual(&p);
            converged = change <= opts.tol && residual <= opts.tol;
        }
    }
    // A NaN or overflowing iterate is an error, not a histogram.
    check_weights(&p, "barycenter")?;
    Ok(BarycenterResult {
        barycenter: p,
        iterations: iters,
        converged,
        change,
        residual,
    })
}

/// `a.max(b)`, but NaN if either is NaN (`f64::max` drops a NaN operand).
fn max_or_nan(a: f64, b: f64) -> f64 {
    if b > a || b.is_nan() {
        b
    } else {
        a
    }
}

/// `LSE_j(row_j + v_j)` with the vectorised `exp` (`buf` is scratch).
fn lse(row: &[f64], v: &[f64], buf: &mut [f64]) -> f64 {
    for ((x, &r), &vj) in buf.iter_mut().zip(row).zip(v) {
        *x = r + vj;
    }
    fastmath::logsumexp_in_place(buf)
}

/// `p ← exp(log_p)`; returns `‖p_new − p_old‖₁` (∞ on the first call).
fn p_step(p: &mut [f64], log_p: &[f64]) -> f64 {
    let mut delta = 0.0;
    for (pj, &lp) in p.iter_mut().zip(log_p) {
        let x = lp.exp();
        if pj.is_finite() {
            delta += (x - *pj).abs();
        } else {
            delta = f64::INFINITY;
        }
        *pj = x;
    }
    delta
}

/// IBP in the log domain on `log K = −C/ε` (and its transpose, so the `Kᵀu`
/// products also read contiguous rows): the debiased solver and the
/// fallback of [`KernelIbp`].
struct LogIbp<'a> {
    n: usize,
    lam: &'a [f64],
    log_b: Vec<f64>,
    log_k: Vec<f64>,
    log_kt: Vec<f64>,
    log_u: Vec<f64>,
    log_v: Vec<f64>,
    log_p: Vec<f64>,
    log_d: Vec<f64>,
    ktu: Vec<f64>,
    buf: Vec<f64>,
}

impl<'a> LogIbp<'a> {
    fn new(hists: &[f64], n: usize, cost: &[f64], lam: &'a [f64], eps: f64) -> Self {
        let k = lam.len();
        let inv = 1.0 / eps;
        let log_k: Vec<f64> = memory_phase::capacity_collect!(cost.iter().map(|&c| -c * inv));
        let mut log_kt = memory_phase::capacity_repeat!(0.0, n * n, (n) as u64 * (n) as u64);
        for i in 0..n {
            for j in 0..n {
                log_kt[j * n + i] = log_k[i * n + j];
            }
        }
        Self {
            n,
            lam,
            log_b: memory_phase::capacity_collect!(hists.iter().map(|&x| safe_ln(x))),
            log_k,
            log_kt,
            log_u: memory_phase::capacity_repeat!(0.0, k * n, (k) as u64 * (n) as u64),
            log_v: memory_phase::capacity_repeat!(0.0, k * n, (k) as u64 * (n) as u64),
            log_p: memory_phase::capacity_repeat!(0.0, n, (n) as u64),
            log_d: memory_phase::capacity_repeat!(0.0, n, (n) as u64),
            ktu: memory_phase::capacity_repeat!(0.0, k * n, (k) as u64 * (n) as u64),
            buf: memory_phase::capacity_repeat!(0.0, n, (n) as u64),
        }
    }

    /// One IBP iteration (plain or debiased); leaves `log p` in `log_p`.
    fn iterate(&mut self, debiased: bool) {
        let (n, k) = (self.n, self.lam.len());
        // u_k = b_k / (K v_k)  →  log u = log b − LSE_j(log K_ij + log v_j)
        for kk in 0..k {
            let lv = &self.log_v[kk * n..(kk + 1) * n];
            for i in 0..n {
                self.log_u[kk * n + i] = self.log_b[kk * n + i]
                    - lse(&self.log_k[i * n..(i + 1) * n], lv, &mut self.buf);
            }
        }
        // log(Kᵀ u_k)_j = LSE_i(log K_ij + log u_i)
        for kk in 0..k {
            let lu = &self.log_u[kk * n..(kk + 1) * n];
            for j in 0..n {
                self.ktu[kk * n + j] = lse(&self.log_kt[j * n..(j + 1) * n], lu, &mut self.buf);
            }
        }
        // log p = Σ_k λ_k (log v_k + log Kᵀu_k)   [+ log d if debiased, without the v factor]
        // (a problem of weight 0 is left out: 0 · (−∞) would be NaN)
        for j in 0..n {
            let mut s = 0.0;
            for kk in 0..k {
                if self.lam[kk] == 0.0 {
                    continue;
                }
                s += self.lam[kk]
                    * if debiased {
                        self.ktu[kk * n + j]
                    } else {
                        self.log_v[kk * n + j] + self.ktu[kk * n + j]
                    };
            }
            self.log_p[j] = if debiased { self.log_d[j] + s } else { s };
        }
        // v_k = p / (Kᵀ u_k)
        for kk in 0..k {
            for j in 0..n {
                self.log_v[kk * n + j] = self.log_p[j] - self.ktu[kk * n + j];
            }
        }
        if debiased {
            // d ← sqrt(d ∘ p / (K d)) in log form: log d ← ½ (log d + log p − LSE_j(log K_ij + log d_j))
            // `log_d` is read by every row: the new values go to `ktu`'s first
            // row (no longer needed in this iteration), then back.
            for i in 0..n {
                let l = lse(&self.log_k[i * n..(i + 1) * n], &self.log_d, &mut self.buf);
                self.ktu[i] = 0.5 * (self.log_d[i] + self.log_p[i] - l);
            }
            self.log_d.copy_from_slice(&self.ktu[..n]);
        }
    }

    /// Largest L¹ marginal residual of the debiased solver's couplings: the
    /// rows of `diag(u_k) K diag(v_k)` against `b_k` (its columns are `p`
    /// after the `v`-step) and the marginal of the self-coupling
    /// `diag(d) K diag(d)` against `p`. NaN if any is.
    fn residual(&mut self, hists: &[f64], p: &[f64]) -> f64 {
        let (n, k) = (self.n, self.lam.len());
        let mut worst = 0.0;
        for kk in 0..k {
            // a problem of weight 0 is not part of the barycenter
            if self.lam[kk] == 0.0 {
                continue;
            }
            let lv = &self.log_v[kk * n..(kk + 1) * n];
            let mut err = 0.0;
            for i in 0..n {
                let l = lse(&self.log_k[i * n..(i + 1) * n], lv, &mut self.buf);
                err += ((self.log_u[kk * n + i] + l).exp() - hists[kk * n + i]).abs();
            }
            worst = max_or_nan(worst, err);
        }
        let mut err = 0.0;
        for i in 0..n {
            let l = lse(&self.log_k[i * n..(i + 1) * n], &self.log_d, &mut self.buf);
            err += ((self.log_d[i] + l).exp() - p[i]).abs();
        }
        max_or_nan(worst, err)
    }
}

/// Plain IBP on stabilised kernels (see the module notes).
struct KernelIbp<'a> {
    n: usize,
    eps: f64,
    lam: &'a [f64],
    hists: &'a [f64],
    cost: &'a [f64],
    /// `K = exp(−C/ε)`, shared by every problem without its own kernel.
    base: Kernel,
    /// A problem's own `K̂_k` after its first absorption.
    own: Vec<Option<Kernel>>,
    fh: Vec<f64>,
    gh: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    t: Vec<f64>,
    log_q: Vec<f64>,
    log_p: Vec<f64>,
    /// `Σ_j |v_kj t_kj − p_j|` per problem: the L¹ column error of each
    /// coupling, set by the last `v`-step.
    cols: Vec<f64>,
    scratch: Vec<f64>,
    fallback: Option<LogIbp<'a>>,
}

impl<'a> KernelIbp<'a> {
    fn new(hists: &'a [f64], n: usize, cost: &'a [f64], lam: &'a [f64], eps: f64) -> Self {
        let k = lam.len();
        let zeros = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
        let mut base = Kernel::new(n, n);
        let mut scratch = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
        base.build(cost, &zeros, &zeros, eps, &mut scratch);
        Self {
            n,
            eps,
            lam,
            hists,
            cost,
            base,
            own: memory_phase::capacity_collect!((0..k).map(|_| None)),
            fh: memory_phase::capacity_repeat!(0.0, k * n, (k) as u64 * (n) as u64),
            gh: memory_phase::capacity_repeat!(0.0, k * n, (k) as u64 * (n) as u64),
            u: memory_phase::capacity_repeat!(1.0, k * n, (k) as u64 * (n) as u64),
            v: memory_phase::capacity_repeat!(1.0, k * n, (k) as u64 * (n) as u64),
            t: memory_phase::capacity_repeat!(0.0, k * n, (k) as u64 * (n) as u64),
            log_q: memory_phase::capacity_repeat!(0.0, k * n, (k) as u64 * (n) as u64),
            log_p: memory_phase::capacity_repeat!(0.0, n, (n) as u64),
            cols: memory_phase::capacity_repeat!(0.0, k, (k) as u64),
            scratch,
            fallback: None,
        }
    }

    /// The `u`-pass of an iteration ([`Self::half_step_u`]), returning the
    /// rows' error of the couplings it started from; `None` after a whole
    /// log-domain iteration instead (a kernel row or column sum vanished).
    fn start(&mut self, omega: f64) -> Option<f64> {
        let rows = self.half_step_u(omega);
        if rows.is_none() {
            self.log_iteration();
        }
        rows
    }

    /// The rest of an iteration after [`Self::half_step_u`]: the `v`-step and
    /// the absorptions it calls for.
    fn finish(&mut self, omega: f64) {
        self.half_step_v(omega);
        for kk in 0..self.lam.len() {
            let r = kk * self.n..(kk + 1) * self.n;
            let b = &self.hists[r.clone()];
            let u_bad = self.u[r.clone()]
                .iter()
                .zip(b)
                .any(|(&x, &bi)| bi > 0.0 && !(x < TAU && x > 1.0 / TAU));
            if u_bad || kernel::out_of_range(&self.v[r]) {
                self.absorb(kk);
            }
        }
    }

    /// `u_k ← b_k / (K̂_k v_k)` (relaxed) and `t_k = K̂_kᵀ u_k` for every
    /// problem. Returns the largest L¹ row error `Σ_i |u_i (K̂ v)_i − b_i|` of
    /// the couplings it started from (read off the same pass, before `u`
    /// moves), or `None` if a kernel row or column sum vanished.
    fn half_step_u(&mut self, omega: f64) -> Option<f64> {
        let n = self.n;
        let ek = ExpK::new();
        let mut worst = 0.0;
        for kk in 0..self.lam.len() {
            // a problem of weight 0 is not part of the barycenter: it is not
            // iterated, so it changes neither the iterates nor the residual
            if self.lam[kk] == 0.0 {
                continue;
            }
            let r = kk * n..(kk + 1) * n;
            let kern = self.own[kk].as_ref().unwrap_or(&self.base);
            let b = &self.hists[r.clone()];
            let u = &mut self.u[r.clone()];
            let t = &mut self.t[r.clone()];
            let mut rows = 0.0;
            let ok = kern.fused(&self.v[r], t, |i, s| {
                // s saturates at f64::MAX: a zero-mass row (u_i = 0) adds
                // b_i = 0 where its sum overflows (0 · ∞ would be NaN)
                rows += (u[i] * s.min(f64::MAX) - b[i]).abs();
                if b[i] > 0.0 {
                    if !(s > 0.0 && s.is_finite()) {
                        return None;
                    }
                    u[i] = relax::step(u[i], s / b[i], omega, &ek);
                } else {
                    u[i] = 0.0;
                }
                Some(u[i])
            });
            // a subnormal column sum would overflow v = p / t: the
            // log-domain iteration takes that step instead
            if !ok || !t.iter().all(|&x| x >= f64::MIN_POSITIVE && x.is_finite()) {
                return None;
            }
            worst = max_or_nan(worst, rows);
        }
        Some(worst)
    }

    /// The largest column error of the couplings after the last `v`-step.
    fn col_err(&self) -> f64 {
        self.cols.iter().fold(0.0, |m, &x| max_or_nan(m, x))
    }

    /// `p = Π_k (v_k ∘ t_k)^{λ_k}`, then `v_k ← p / t_k` (relaxed per column,
    /// see the module notes).
    fn half_step_v(&mut self, omega: f64) {
        let (n, k) = (self.n, self.lam.len());
        self.cols.fill(0.0);
        for kk in 0..k {
            for j in 0..n {
                self.log_q[kk * n + j] = (self.v[kk * n + j] * self.t[kk * n + j]).ln();
            }
        }
        for j in 0..n {
            let mut s = 0.0;
            for kk in 0..k {
                // a problem of weight 0 is left out: 0 · (−∞) would be NaN
                if self.lam[kk] != 0.0 {
                    s += self.lam[kk] * self.log_q[kk * n + j];
                }
            }
            self.log_p[j] = s;
        }
        for j in 0..n {
            let lp = self.log_p[j];
            let relaxed = omega != 1.0 && {
                let mut far = false;
                for kk in 0..k {
                    far |= self.lam[kk] != 0.0 && (lp - self.log_q[kk * n + j]).abs() >= 0.1;
                }
                !far || {
                    let mut g = 0.0;
                    for kk in 0..k {
                        if self.lam[kk] != 0.0 {
                            let lq = self.log_q[kk * n + j];
                            g += self.lam[kk] * lq.exp() * (omega * (lp - lq)).exp_m1();
                        }
                    }
                    g <= 0.0
                }
            };
            let p = lp.exp();
            for kk in 0..k {
                if self.lam[kk] == 0.0 {
                    continue;
                }
                let e = kk * n + j;
                self.v[e] = if relaxed {
                    self.v[e] * (omega * (lp - self.log_q[e])).exp()
                } else {
                    p / self.t[e]
                };
                // the coupling's column j is now v_kj t_kj
                self.cols[kk] += (self.v[e] * self.t[e] - p).abs();
            }
        }
    }

    /// Largest L¹ marginal residual of the couplings `diag(u_k) K̂_k diag(v_k)`:
    /// rows against `b_k`, columns against `p` (not exact after a relaxed
    /// `v`-step). Both marginals come from one pass over each kernel (for the
    /// last iterate, which no further `u`-pass measures). NaN if any is.
    fn residual(&mut self, p: &[f64]) -> f64 {
        let n = self.n;
        let mut worst = 0.0;
        for kk in 0..self.lam.len() {
            if self.lam[kk] == 0.0 {
                continue;
            }
            let r = kk * n..(kk + 1) * n;
            let kern = self.own[kk].as_ref().unwrap_or(&self.base);
            let (b, u, v) = (&self.hists[r.clone()], &self.u[r.clone()], &self.v[r]);
            let col = &mut self.scratch;
            col.fill(0.0);
            let mut rows = 0.0;
            for i in 0..n {
                let row = kern.row(i);
                // a zero-mass row (u_i = 0) adds b_i = 0 where its sum overflows
                rows += (u[i] * fastmath::dot(row, v).min(f64::MAX) - b[i]).abs();
                for (c, &x) in col.iter_mut().zip(row) {
                    *c += u[i] * x;
                }
            }
            let mut cols = 0.0;
            for ((&c, &vj), &pj) in col.iter().zip(v).zip(p) {
                cols += (vj * c - pj).abs();
            }
            worst = max_or_nan(max_or_nan(worst, rows), cols);
        }
        worst
    }

    /// Absorb problem `kk`'s scalings into its potentials and rebuild its own kernel.
    fn absorb(&mut self, kk: usize) {
        let (n, eps) = (self.n, self.eps);
        let r = kk * n..(kk + 1) * n;
        kernel::absorb(&mut self.fh[r.clone()], &mut self.u[r.clone()], eps);
        kernel::absorb(&mut self.gh[r.clone()], &mut self.v[r.clone()], eps);
        let kern = self.own[kk].get_or_insert_with(|| Kernel::new(n, n));
        kern.build(
            self.cost,
            &self.fh[r.clone()],
            &self.gh[r],
            eps,
            &mut self.scratch,
        );
    }

    /// A kernel row or column vanished: one log-domain iteration from the
    /// current potentials, after which every problem has its own kernel.
    fn log_iteration(&mut self) {
        let (n, k, eps) = (self.n, self.lam.len(), self.eps);
        let inv = 1.0 / eps;
        let fb = self
            .fallback
            .get_or_insert_with(|| LogIbp::new(self.hists, n, self.cost, self.lam, eps));
        for e in 0..k * n {
            fb.log_u[e] = self.fh[e] * inv + safe_ln(self.u[e]);
            fb.log_v[e] = self.gh[e] * inv + safe_ln(self.v[e]);
        }
        fb.iterate(false);
        for e in 0..k * n {
            self.fh[e] = eps * fb.log_u[e];
            self.gh[e] = eps * fb.log_v[e];
            self.u[e] = 1.0;
            self.v[e] = 1.0;
        }
        self.log_p.copy_from_slice(&fb.log_p);
        // a log-domain `v`-step is plain: the columns are `p` up to rounding
        self.cols.fill(0.0);
        for kk in 0..k {
            let r = kk * n..(kk + 1) * n;
            let kern = self.own[kk].get_or_insert_with(|| Kernel::new(n, n));
            kern.build(
                self.cost,
                &self.fh[r.clone()],
                &self.gh[r],
                eps,
                &mut self.scratch,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barycenter_of_identical_inputs_is_the_input_up_to_blur() {
        // With a single histogram (k=1) the IBP fixed point is that histogram.
        let b = [0.1, 0.2, 0.3, 0.4];
        let mut c = vec![0.0; 16];
        for i in 0..4 {
            for j in 0..4 {
                c[i * 4 + j] = ((i as f64) - (j as f64)).powi(2);
            }
        }
        // Plain IBP minimises OT_ε(p, b), whose minimiser is a *blurred* b
        // (entropic bias); it must still be a probability vector.
        let r = barycenter(
            &b,
            4,
            &c,
            &[1.0],
            &BarycenterOptions {
                reg: 0.5,
                tol: 1e-12,
                ..Default::default()
            },
        )
        .unwrap();
        let s: f64 = r.barycenter.iter().sum();
        assert!((s - 1.0).abs() < 1e-8, "{:?}", r.barycenter);
        // The debiased barycenter (Janati et al. 2020) of a single histogram is
        // that histogram.
        let r = barycenter(
            &b,
            4,
            &c,
            &[1.0],
            &BarycenterOptions {
                reg: 0.5,
                tol: 1e-13,
                debiased: true,
                ..Default::default()
            },
        )
        .unwrap();
        for i in 0..4 {
            assert!(
                (r.barycenter[i] - b[i]).abs() < 1e-6,
                "debiased: {:?}",
                r.barycenter
            );
        }
    }

    /// `(i − j)²/(n−1)²` on a grid of `n` points.
    fn grid_cost(n: usize) -> Vec<f64> {
        let h = 1.0 / (n - 1) as f64;
        (0..n * n)
            .map(|e| ((e / n) as f64 - (e % n) as f64).powi(2) * h * h)
            .collect()
    }

    fn bump(n: usize, centre: f64, width: f64, zero_below: f64) -> Vec<f64> {
        let mut v: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64 / (n - 1) as f64 - centre) / width;
                let x = (-0.5 * t * t).exp();
                if x < zero_below {
                    0.0
                } else {
                    x
                }
            })
            .collect();
        let s: f64 = v.iter().sum();
        v.iter_mut().for_each(|x| *x /= s);
        v
    }

    /// Log-domain IBP to convergence (the reference form).
    fn log_ibp(hists: &[f64], n: usize, cost: &[f64], lam: &[f64], reg: f64) -> Vec<f64> {
        let mut s = LogIbp::new(hists, n, cost, lam, reg);
        let mut p = vec![f64::NAN; n];
        for _ in 0..200_000 {
            s.iterate(false);
            if p_step(&mut p, &s.log_p) <= 1e-15 {
                break;
            }
        }
        p
    }

    #[test]
    fn kernel_iterations_match_the_log_domain_and_relaxation_keeps_the_fixed_point() {
        let n = 24;
        let cost = grid_cost(n);
        // a histogram with exact zeros exercises the u = 0 rows
        let hists = [
            bump(n, 0.2, 0.1, 0.0),
            bump(n, 0.5, 0.08, 1e-3),
            bump(n, 0.8, 0.12, 0.0),
        ]
        .concat();
        let lam = [0.2, 0.3, 0.5];
        let (mut lg, mut kn) = (
            LogIbp::new(&hists, n, &cost, &lam, 0.01),
            KernelIbp::new(&hists, n, &cost, &lam, 0.01),
        );
        for _ in 0..40 {
            lg.iterate(false);
            // no kernel row or column vanishes here: no log-domain iteration
            assert!(kn.half_step_u(1.0).is_some());
            kn.finish(1.0);
        }
        for (a, b) in lg.log_p.iter().zip(&kn.log_p) {
            assert!((a.exp() - b.exp()).abs() < 1e-13, "{a} vs {b}");
        }
        let opts = |overrelaxation| BarycenterOptions {
            reg: 0.01,
            tol: 1e-14,
            max_iter: 100_000,
            overrelaxation,
            ..Default::default()
        };
        let plain = barycenter(&hists, n, &cost, &lam, &opts(false)).unwrap();
        let fast = barycenter(&hists, n, &cost, &lam, &opts(true)).unwrap();
        assert!(plain.converged && fast.converged);
        assert!(
            fast.iterations < plain.iterations,
            "{} vs {}",
            fast.iterations,
            plain.iterations
        );
        let reference = log_ibp(&hists, n, &cost, &lam, 0.01);
        for (r, x) in [&plain, &fast].iter().zip(["plain", "relaxed"]) {
            let d = r
                .barycenter
                .iter()
                .zip(&reference)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(d < 1e-11, "{x}: {d}");
        }
    }

    #[test]
    fn underflowing_and_huge_scalings_take_the_stabilised_paths() {
        // ε = 1e-3 on a 16-point grid: exp(−C/ε) underflows for |i − j| ≥ 7, and
        // two narrow bumps at the ends push the scalings far out of [1/τ, τ].
        let n = 16;
        let cost = grid_cost(n);
        let hists = [bump(n, 0.0, 0.05, 1e-12), bump(n, 1.0, 0.05, 1e-12)].concat();
        let lam = [0.5, 0.5];
        for reg in [1e-3, 2e-2] {
            let reference = log_ibp(&hists, n, &cost, &lam, reg);
            let r = barycenter(
                &hists,
                n,
                &cost,
                &lam,
                &BarycenterOptions {
                    reg,
                    tol: 1e-14,
                    max_iter: 100_000,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(r.converged, "ε {reg}");
            let d = r
                .barycenter
                .iter()
                .zip(&reference)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(d < 1e-10, "ε {reg}: {d}");
        }
    }

    #[test]
    fn a_vanishing_kernel_takes_a_log_domain_iteration() {
        // C ≥ 5 everywhere and ε = 5e-3: exp(−C/ε) is zero in every entry, so the
        // first iteration is redone in the log domain and every problem then runs
        // on its own stabilised kernel.
        let n = 12;
        let cost: Vec<f64> = grid_cost(n).iter().map(|c| c + 5.0).collect();
        let hists = [bump(n, 0.3, 0.2, 0.0), bump(n, 0.6, 0.15, 0.0)].concat();
        let lam = [0.5, 0.5];
        let reference = log_ibp(&hists, n, &cost, &lam, 5e-3);
        let r = barycenter(
            &hists,
            n,
            &cost,
            &lam,
            &BarycenterOptions {
                reg: 5e-3,
                tol: 1e-14,
                max_iter: 100_000,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r.converged);
        let d = r
            .barycenter
            .iter()
            .zip(&reference)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(d < 1e-10, "{d}");
    }

    #[test]
    fn residuals_propagate_nan() {
        assert_eq!(max_or_nan(1.0, 2.0), 2.0);
        assert_eq!(max_or_nan(2.0, 1.0), 2.0);
        assert!(max_or_nan(f64::NAN, 1.0).is_nan());
        assert!(max_or_nan(1.0, f64::NAN).is_nan());
    }

    #[test]
    fn symmetric_pair_gives_symmetric_barycenter() {
        let b1 = [1.0, 0.0, 0.0];
        let b2 = [0.0, 0.0, 1.0];
        let hists = [b1, b2].concat();
        let mut c = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                c[i * 3 + j] = ((i as f64) - (j as f64)).powi(2);
            }
        }
        let r = barycenter(
            &hists,
            3,
            &c,
            &[0.5, 0.5],
            &BarycenterOptions {
                reg: 0.5,
                tol: 1e-12,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((r.barycenter[0] - r.barycenter[2]).abs() < 1e-9);
        assert!(r.barycenter[1] > r.barycenter[0]); // mass concentrates at the midpoint
        let s: f64 = r.barycenter.iter().sum();
        assert!((s - 1.0).abs() < 1e-8);
    }
}
