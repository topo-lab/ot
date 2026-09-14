//! Entropic optimal transport (Sinkhorn) — dense CPU reference.
//!
//! Problem: `min_P ⟨P, C⟩ + ε KL(P | a ⊗ b)` s.t. `P 1 = a`, `Pᵀ 1 = b`
//! (Cuturi 2013, *Sinkhorn Distances*, NIPS; arXiv:1306.0895).
//!
//! We work in the **log domain** with dual potentials `f ∈ ℝⁿ`, `g ∈ ℝᵐ`:
//!
//! ```text
//! f_i ← −ε · LSE_j [ log b_j + (g_j − C_ij)/ε ]
//! g_j ← −ε · LSE_i [ log a_i + (f_i − C_ij)/ε ]
//! P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)
//! ```
//!
//! which is the stabilised form of Schmitzer 2019 (*Stabilized Sparse Scaling
//! Algorithms for Entropy Regularized Transport Problems*, SIAM J. Sci. Comput.,
//! arXiv:1610.06519) and the update used by Feydy et al. 2019 (*Interpolating
//! between Optimal Transport and MMD using Sinkhorn Divergences*, AISTATS,
//! arXiv:1810.08278). Absorbing the potentials into the exponent means no
//! overflow for any ε > 0. The classical multiplicative form
//! (`u = a ./ K v`) is also provided ([`Method::Dense`]) for large ε where it
//! is faster and safe.
//!
//! **ε-scaling** (Schmitzer 2019 §3; Kosowsky & Yuille 1994): start at
//! `ε₀ = max C` and geometrically decrease to the target, warm-starting the
//! potentials. This cuts iteration counts by orders of magnitude at small ε.
//!
//! **Sinkhorn divergence** (Genevay, Peyré, Cuturi 2018; Feydy et al. 2019):
//! `S_ε(α,β) = OT_ε(α,β) − ½ OT_ε(α,α) − ½ OT_ε(β,β)`, positive definite and
//! metrising weak convergence. Symmetric terms use the symmetric fixed-point
//! iteration `f ← ½(f + T(f))`.

use crate::util::{check_balanced, check_cost, check_weights, logsumexp, max_abs, safe_ln};
use crate::OtError;

/// How the Sinkhorn iterations are carried out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Log-domain (stabilised) iterations. Default; safe for any ε.
    Log,
    /// Multiplicative iterations on `K = exp(−C/ε)`. Faster for large ε, but
    /// under/overflows when `max(C)/ε ≳ 700`. Falls back to `Log` automatically
    /// if `K` underflows to zero in a row or column.
    Dense,
}

/// Solver options.
#[derive(Clone, Debug)]
pub struct SinkhornOptions {
    /// Entropic regularisation ε > 0 (in cost units).
    pub reg: f64,
    /// Maximum number of full (f,g) sweeps at the final ε.
    pub max_iter: usize,
    /// Stop when the L¹ marginal violation `‖P1 − a‖₁ + ‖Pᵀ1 − b‖₁` drops below this.
    pub tol: f64,
    /// Iteration scheme.
    pub method: Method,
    /// Use ε-scaling: geometric schedule from `max(C)` down to `reg` with this
    /// ratio per step (`0 < ratio < 1`). `None` disables scaling.
    pub epsilon_scaling: Option<f64>,
    /// Check convergence every `check_every` sweeps (the check costs a matvec).
    pub check_every: usize,
}

impl Default for SinkhornOptions {
    fn default() -> Self {
        Self {
            reg: 0.1,
            max_iter: 10_000,
            tol: 1e-9,
            method: Method::Log,
            epsilon_scaling: Some(0.5),
            check_every: 10,
        }
    }
}

/// Output of a Sinkhorn run.
#[derive(Clone, Debug)]
pub struct SinkhornResult {
    /// Dual potential on the source side (length n).
    pub f: Vec<f64>,
    /// Dual potential on the target side (length m).
    pub g: Vec<f64>,
    /// Transport cost `⟨P, C⟩` of the final (approximately feasible) plan.
    pub transport_cost: f64,
    /// Dual objective `⟨f, a⟩ + ⟨g, b⟩` (equals `OT_ε` at convergence).
    pub dual_value: f64,
    /// Final marginal violation (L¹).
    pub marginal_error: f64,
    /// Total sweeps performed (all ε levels).
    pub iterations: usize,
    /// Whether `marginal_error ≤ tol` at the final ε.
    pub converged: bool,
}

impl SinkhornResult {
    /// Materialise the dense plan `P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)`.
    pub fn plan(&self, a: &[f64], b: &[f64], cost: &[f64], reg: f64) -> Vec<f64> {
        let n = a.len();
        let m = b.len();
        let mut p = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                p[i * m + j] =
                    a[i] * b[j] * ((self.f[i] + self.g[j] - cost[i * m + j]) / reg).exp();
            }
        }
        p
    }
}

/// Solve entropic OT between histograms `a` (n) and `b` (m) with cost `C` (n×m).
///
/// `a` and `b` must have equal mass (up to `MASS_TOL`); zero entries are allowed.
pub fn sinkhorn(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    opts: &SinkhornOptions,
) -> Result<SinkhornResult, OtError> {
    let n = a.len();
    let m = b.len();
    let sa = check_weights(a, "a")?;
    let sb = check_weights(b, "b")?;
    check_balanced(sa, sb)?;
    check_cost(cost, n, m)?;
    if !(opts.reg > 0.0) || !opts.reg.is_finite() {
        return Err(OtError::InvalidParameter("reg", opts.reg));
    }
    if let Some(r) = opts.epsilon_scaling {
        if !(r > 0.0 && r < 1.0) {
            return Err(OtError::InvalidParameter("epsilon_scaling", r));
        }
    }
    // Symmetric problem (a = b, C = Cᵀ): the alternating scheme converges at
    // rate 1 − O(e^{−max C/ε}) and can stall for decoupled inputs, while the
    // averaged fixed point of Feydy et al. 2019 converges fast. Detect and route.
    if n == m && a == b && is_symmetric(cost, n) {
        return symmetric_sinkhorn(a, cost, opts);
    }
    let state = LogState::new(a, b, cost);
    let mut f = vec![0.0; n];
    let mut g = vec![0.0; m];
    let mut total_iters = 0;
    let mut converged = false;

    // ε schedule: max C → reg geometrically. Levels above reg run a fixed
    // budget of sweeps; only the final level is iterated to tolerance.
    let mut schedule = Vec::new();
    if let Some(ratio) = opts.epsilon_scaling {
        let cmax = max_abs(cost).max(opts.reg);
        let mut e = cmax;
        while e > opts.reg * (1.0 + 1e-12) {
            schedule.push(e);
            e *= ratio;
        }
    }
    schedule.push(opts.reg);
    let n_levels = schedule.len();
    for (li, &eps) in schedule.iter().enumerate() {
        let last = li + 1 == n_levels;
        let budget = if last {
            opts.max_iter
        } else {
            opts.max_iter.min(50)
        };
        let (it, hit) = match opts.method {
            Method::Log => state.iterate_log(
                &mut f,
                &mut g,
                eps,
                budget,
                opts.tol,
                opts.check_every,
                last,
            ),
            Method::Dense => {
                match state.iterate_dense(
                    &mut f,
                    &mut g,
                    eps,
                    budget,
                    opts.tol,
                    opts.check_every,
                    last,
                ) {
                    Some(r) => r,
                    None => state.iterate_log(
                        &mut f,
                        &mut g,
                        eps,
                        budget,
                        opts.tol,
                        opts.check_every,
                        last,
                    ),
                }
            }
        };
        total_iters += it;
        if last {
            converged = hit;
        }
    }
    // `converged` reports whether the stopping rule fired. `marginal_error`
    // is recomputed over both marginals and can differ from the in-loop row
    // check by rounding, so it is not re-tested against `tol` here.
    let (tc, err) = state.cost_and_marginal_error(&f, &g, opts.reg);
    let dual = dot(&f, a) + dot(&g, b);
    Ok(SinkhornResult {
        f,
        g,
        transport_cost: tc,
        dual_value: dual,
        marginal_error: err,
        iterations: total_iters,
        converged,
    })
}

/// Sinkhorn divergence `S_ε(α, β)` for point clouds with a supplied cost
/// function via the three cost matrices `C_xy` (n×m), `C_xx` (n×n), `C_yy` (m×m).
///
/// Returns `(S_ε, OT_ε(α,β), OT_ε(α,α), OT_ε(β,β))` where each `OT_ε` is the
/// **transport cost** `⟨P, C⟩` of the entropic plan (not the entropic dual),
/// matching POT's `sinkhorn2`. The divergence built from dual values is
/// available via [`sinkhorn_divergence_dual`].
pub fn sinkhorn_divergence(
    a: &[f64],
    b: &[f64],
    c_xy: &[f64],
    c_xx: &[f64],
    c_yy: &[f64],
    opts: &SinkhornOptions,
) -> Result<(f64, f64, f64, f64), OtError> {
    let xy = sinkhorn(a, b, c_xy, opts)?;
    let xx = symmetric_sinkhorn(a, c_xx, opts)?;
    let yy = symmetric_sinkhorn(b, c_yy, opts)?;
    let s = xy.transport_cost - 0.5 * (xx.transport_cost + yy.transport_cost);
    Ok((s, xy.transport_cost, xx.transport_cost, yy.transport_cost))
}

/// Same as [`sinkhorn_divergence`] but combining dual objectives
/// `⟨f,a⟩+⟨g,b⟩`, which is the definition in Feydy et al. 2019 (their Eq. 2).
pub fn sinkhorn_divergence_dual(
    a: &[f64],
    b: &[f64],
    c_xy: &[f64],
    c_xx: &[f64],
    c_yy: &[f64],
    opts: &SinkhornOptions,
) -> Result<f64, OtError> {
    let xy = sinkhorn(a, b, c_xy, opts)?;
    let xx = symmetric_sinkhorn(a, c_xx, opts)?;
    let yy = symmetric_sinkhorn(b, c_yy, opts)?;
    Ok(xy.dual_value - 0.5 * (xx.dual_value + yy.dual_value))
}

/// Symmetric problem `OT_ε(α, α)` solved with the averaged fixed point
/// `f ← ½ (f + T_ε(f))` (Feydy et al. 2019 §3.2), which converges where the
/// plain alternating scheme oscillates. Returns a result with `g = f`.
pub fn symmetric_sinkhorn(
    a: &[f64],
    cost: &[f64],
    opts: &SinkhornOptions,
) -> Result<SinkhornResult, OtError> {
    let n = a.len();
    check_weights(a, "a")?;
    check_cost(cost, n, n)?;
    if !(opts.reg > 0.0) {
        return Err(OtError::InvalidParameter("reg", opts.reg));
    }
    let state = LogState::new(a, a, cost);
    let mut f = vec![0.0; n];
    let mut tmp = vec![0.0; n];
    let mut buf = vec![0.0; n];
    let mut schedule = Vec::new();
    if let Some(ratio) = opts.epsilon_scaling {
        let mut e = max_abs(cost).max(opts.reg);
        while e > opts.reg * (1.0 + 1e-12) {
            schedule.push(e);
            e *= ratio;
        }
    }
    schedule.push(opts.reg);
    let mut iters = 0;
    let mut err = f64::INFINITY;
    let mut converged = false;
    let n_levels = schedule.len();
    for (li, &eps) in schedule.iter().enumerate() {
        let last = li + 1 == n_levels;
        let budget = if last {
            opts.max_iter
        } else {
            opts.max_iter.min(50)
        };
        for it in 0..budget {
            // tmp = T(f): tmp_i = −ε LSE_j[ log a_j + (f_j − C_ij)/ε ]
            state.update_f(&f, eps, &mut tmp, &mut buf);
            let mut delta = 0.0_f64;
            for i in 0..n {
                let nf = 0.5 * (f[i] + tmp[i]);
                delta = delta.max((nf - f[i]).abs());
                f[i] = nf;
            }
            iters += 1;
            if last && (it % opts.check_every == 0) {
                let (_, e) = state.cost_and_marginal_error(&f, &f, eps);
                err = e;
                if e <= opts.tol {
                    converged = true;
                    break;
                }
            } else if !last && delta < 1e-12 * eps {
                break;
            }
        }
    }
    let (tc, e) = state.cost_and_marginal_error(&f, &f, opts.reg);
    err = err.min(e);
    let dual = 2.0 * dot(&f, a);
    Ok(SinkhornResult {
        g: f.clone(),
        f,
        transport_cost: tc,
        dual_value: dual,
        marginal_error: err,
        iterations: iters,
        converged,
    })
}

/// Shared state: log-weights and the cost matrix.
struct LogState<'a> {
    a: &'a [f64],
    b: &'a [f64],
    log_a: Vec<f64>,
    log_b: Vec<f64>,
    cost: &'a [f64],
    n: usize,
    m: usize,
}

impl<'a> LogState<'a> {
    fn new(a: &'a [f64], b: &'a [f64], cost: &'a [f64]) -> Self {
        Self {
            a,
            b,
            log_a: a.iter().map(|&x| safe_ln(x)).collect(),
            log_b: b.iter().map(|&x| safe_ln(x)).collect(),
            cost,
            n: a.len(),
            m: b.len(),
        }
    }

    /// `out_i = −ε LSE_j[ log b_j + (g_j − C_ij)/ε ]`
    #[inline]
    fn update_f(&self, g: &[f64], eps: f64, out: &mut [f64], buf: &mut [f64]) {
        let m = self.m;
        let inv = 1.0 / eps;
        for i in 0..self.n {
            let row = &self.cost[i * m..(i + 1) * m];
            for j in 0..m {
                buf[j] = self.log_b[j] + (g[j] - row[j]) * inv;
            }
            out[i] = -eps * logsumexp(&buf[..m]);
        }
    }

    /// `out_j = −ε LSE_i[ log a_i + (f_i − C_ij)/ε ]` — column sweep, done as
    /// a running max/sum over rows so the cost matrix is read once, row-major.
    #[inline]
    fn update_g(&self, f: &[f64], eps: f64, out: &mut [f64], mx: &mut [f64], sm: &mut [f64]) {
        let m = self.m;
        let inv = 1.0 / eps;
        for j in 0..m {
            mx[j] = f64::NEG_INFINITY;
        }
        for i in 0..self.n {
            let row = &self.cost[i * m..(i + 1) * m];
            let fi = self.log_a[i] + f[i] * inv;
            for j in 0..m {
                let v = fi - row[j] * inv;
                if v > mx[j] {
                    mx[j] = v;
                }
            }
        }
        for j in 0..m {
            sm[j] = 0.0;
        }
        for i in 0..self.n {
            let row = &self.cost[i * m..(i + 1) * m];
            let fi = self.log_a[i] + f[i] * inv;
            for j in 0..m {
                sm[j] += (fi - row[j] * inv - mx[j]).exp();
            }
        }
        // `check_weights` guarantees at least one a_i > 0, so every mx[j] is finite.
        for j in 0..m {
            out[j] = -eps * (mx[j] + sm[j].ln());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn iterate_log(
        &self,
        f: &mut [f64],
        g: &mut [f64],
        eps: f64,
        budget: usize,
        tol: f64,
        check_every: usize,
        to_tolerance: bool,
    ) -> (usize, bool) {
        let (n, m) = (self.n, self.m);
        let mut buf = vec![0.0; m];
        let mut mx = vec![0.0; m];
        let mut sm = vec![0.0; m];
        let mut fnew = vec![0.0; n];
        let mut gnew = vec![0.0; m];
        let mut iters = 0;
        let mut hit = false;
        for it in 0..budget {
            self.update_f(g, eps, &mut fnew, &mut buf);
            f.copy_from_slice(&fnew);
            self.update_g(f, eps, &mut gnew, &mut mx, &mut sm);
            let mut delta = 0.0_f64;
            for j in 0..m {
                delta = delta.max((gnew[j] - g[j]).abs());
            }
            g.copy_from_slice(&gnew);
            iters += 1;
            if to_tolerance {
                if it % check_every == 0 {
                    // After a g-update, Pᵀ1 = b exactly; only the row marginal can be off.
                    let err = self.row_marginal_error(f, g, eps);
                    if err <= tol {
                        hit = true;
                        break;
                    }
                }
            } else if delta < 1e-9 * eps {
                break;
            }
        }
        if to_tolerance && !hit {
            // Budget exhausted between checks (or check_every > budget): test
            // the final iterate with the same criterion as the in-loop check.
            hit = self.row_marginal_error(f, g, eps) <= tol;
        }
        (iters, hit)
    }

    /// Multiplicative Sinkhorn on `K = exp(−C/ε)`. Returns `None` if K
    /// underflows (a zero row/column sum), so the caller can fall back to log.
    #[allow(clippy::too_many_arguments)]
    fn iterate_dense(
        &self,
        f: &mut [f64],
        g: &mut [f64],
        eps: f64,
        budget: usize,
        tol: f64,
        check_every: usize,
        to_tolerance: bool,
    ) -> Option<(usize, bool)> {
        let (n, m) = (self.n, self.m);
        let inv = 1.0 / eps;
        let k: Vec<f64> = self.cost.iter().map(|&c| (-c * inv).exp()).collect();
        // Warm start: u = exp(f/ε), v = exp(g/ε) (with the a⊗b reference measure).
        let mut u: Vec<f64> = f.iter().map(|&x| (x * inv).exp()).collect();
        let mut v: Vec<f64> = g.iter().map(|&x| (x * inv).exp()).collect();
        let mut kv = vec![0.0; n];
        let mut ktu = vec![0.0; m];
        let mut iters = 0;
        let mut hit = false;
        for it in 0..budget {
            // kv_i = Σ_j K_ij b_j v_j ; u_i = 1 / kv_i   (P_ij = a_i u_i K_ij b_j v_j)
            for i in 0..n {
                let row = &k[i * m..(i + 1) * m];
                let mut s = 0.0;
                for j in 0..m {
                    s += row[j] * self.b[j] * v[j];
                }
                kv[i] = s;
            }
            for i in 0..n {
                if self.a[i] > 0.0 && !(kv[i] > 0.0 && kv[i].is_finite()) {
                    return None;
                }
                u[i] = if kv[i] > 0.0 { 1.0 / kv[i] } else { 0.0 };
            }
            for j in 0..m {
                ktu[j] = 0.0;
            }
            for i in 0..n {
                let row = &k[i * m..(i + 1) * m];
                let au = self.a[i] * u[i];
                for j in 0..m {
                    ktu[j] += row[j] * au;
                }
            }
            let mut delta = 0.0_f64;
            for j in 0..m {
                if self.b[j] > 0.0 && !(ktu[j] > 0.0 && ktu[j].is_finite()) {
                    return None;
                }
                let nv = if ktu[j] > 0.0 { 1.0 / ktu[j] } else { 0.0 };
                delta = delta.max((nv - v[j]).abs() / nv.abs().max(1e-300));
                v[j] = nv;
            }
            iters += 1;
            if to_tolerance {
                if it % check_every == 0 {
                    // row marginal: a_i u_i Σ_j K_ij b_j v_j  vs a_i
                    let mut err = 0.0;
                    for i in 0..n {
                        let row = &k[i * m..(i + 1) * m];
                        let mut s = 0.0;
                        for j in 0..m {
                            s += row[j] * self.b[j] * v[j];
                        }
                        err += (self.a[i] * u[i] * s - self.a[i]).abs();
                    }
                    if err <= tol {
                        hit = true;
                        break;
                    }
                }
            } else if delta < 1e-9 {
                break;
            }
        }
        if to_tolerance && !hit {
            let mut err = 0.0;
            for i in 0..n {
                let row = &k[i * m..(i + 1) * m];
                let mut s = 0.0;
                for j in 0..m {
                    s += row[j] * self.b[j] * v[j];
                }
                err += (self.a[i] * u[i] * s - self.a[i]).abs();
            }
            hit = err <= tol;
        }
        for i in 0..n {
            f[i] = if u[i] > 0.0 { eps * u[i].ln() } else { 0.0 };
        }
        for j in 0..m {
            g[j] = if v[j] > 0.0 { eps * v[j].ln() } else { 0.0 };
        }
        Some((iters, hit))
    }

    fn row_marginal_error(&self, f: &[f64], g: &[f64], eps: f64) -> f64 {
        let m = self.m;
        let inv = 1.0 / eps;
        let mut err = 0.0;
        for i in 0..self.n {
            let row = &self.cost[i * m..(i + 1) * m];
            let mut s = 0.0;
            for j in 0..m {
                s += self.b[j] * ((f[i] + g[j] - row[j]) * inv).exp();
            }
            err += (self.a[i] * s - self.a[i]).abs();
        }
        err
    }

    /// `(⟨P, C⟩, ‖P1 − a‖₁ + ‖Pᵀ1 − b‖₁)` without materialising `P`.
    fn cost_and_marginal_error(&self, f: &[f64], g: &[f64], eps: f64) -> (f64, f64) {
        let m = self.m;
        let inv = 1.0 / eps;
        let mut col = vec![0.0; m];
        let mut tc = 0.0;
        let mut err = 0.0;
        for i in 0..self.n {
            let row = &self.cost[i * m..(i + 1) * m];
            let mut rs = 0.0;
            for j in 0..m {
                let p = self.a[i] * self.b[j] * ((f[i] + g[j] - row[j]) * inv).exp();
                rs += p;
                col[j] += p;
                tc += p * row[j];
            }
            err += (rs - self.a[i]).abs();
        }
        for j in 0..m {
            err += (col[j] - self.b[j]).abs();
        }
        (tc, err)
    }
}

fn is_symmetric(c: &[f64], n: usize) -> bool {
    for i in 0..n {
        for j in (i + 1)..n {
            if c[i * n + j] != c[j * n + i] {
                return false;
            }
        }
    }
    true
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_point_symmetric_problem_is_exact() {
        // a = b = (½, ½), C = [[0,1],[1,0]]. By symmetry the plan is
        // P = [[p, ½−p],[½−p, p]] with p = ½ σ where σ = 1/(1+e^{−1/ε}).
        let a = [0.5, 0.5];
        let c = [0.0, 1.0, 1.0, 0.0];
        let opts = SinkhornOptions {
            reg: 0.5,
            tol: 1e-13,
            ..Default::default()
        };
        let r = sinkhorn(&a, &a, &c, &opts).unwrap();
        let p = r.plan(&a, &a, &c, 0.5);
        let sigma = 1.0 / (1.0 + (-1.0f64 / 0.5).exp());
        let (p00, expected) = (p[0], 0.5 * sigma);
        assert!(
            (p00 - expected).abs() < 1e-9,
            "p00={p00} expected {expected}"
        );
        assert!(r.converged);
        // transport cost = 2 * (½−p) * 1
        assert!((r.transport_cost - (1.0 - sigma)).abs() < 1e-9);
    }

    #[test]
    fn dense_and_log_agree() {
        let a = [0.2, 0.3, 0.5];
        let b = [0.6, 0.4];
        let c = [0.0, 1.0, 0.5, 0.5, 2.0, 0.1];
        let base = SinkhornOptions {
            reg: 0.3,
            tol: 1e-12,
            ..Default::default()
        };
        let r1 = sinkhorn(&a, &b, &c, &base).unwrap();
        let r2 = sinkhorn(
            &a,
            &b,
            &c,
            &SinkhornOptions {
                method: Method::Dense,
                ..base.clone()
            },
        )
        .unwrap();
        let r3 = sinkhorn(
            &a,
            &b,
            &c,
            &SinkhornOptions {
                epsilon_scaling: None,
                ..base.clone()
            },
        )
        .unwrap();
        assert!((r1.transport_cost - r2.transport_cost).abs() < 1e-9);
        assert!((r1.transport_cost - r3.transport_cost).abs() < 1e-9);
    }

    #[test]
    fn divergence_of_identical_measures_is_zero() {
        let a = [0.25, 0.25, 0.5];
        let c = [0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0];
        let opts = SinkhornOptions {
            reg: 0.2,
            tol: 1e-12,
            ..Default::default()
        };
        let (s, _, _, _) = sinkhorn_divergence(&a, &a, &c, &c, &c, &opts).unwrap();
        assert!(s.abs() < 1e-8, "S={s}");
        let sd = sinkhorn_divergence_dual(&a, &a, &c, &c, &c, &opts).unwrap();
        assert!(sd.abs() < 1e-8, "S_dual={sd}");
    }

    #[test]
    fn symmetric_input_is_routed_to_the_averaged_scheme_and_near_symmetric_input_reports_stall() {
        // Two far-apart points: C/ε ≈ 16, so the alternating scheme contracts
        // at rate ≈ 1 − 1e-7 and cannot reach tol within any sane budget.
        let a = [0.24260220860119489, 0.7573977913988051];
        let x = [
            0.011916286918773724,
            0.07839020989670671,
            0.9917299863667949,
            0.8920620059038714,
        ];
        let c = crate::cost::pairwise(&x, &x, 2, crate::cost::Metric::SqEuclidean).unwrap();
        let opts = SinkhornOptions {
            reg: 0.1,
            tol: 1e-11,
            max_iter: 2000,
            ..Default::default()
        };
        let sym = sinkhorn(&a, &a, &c, &opts).unwrap();
        assert!(
            sym.converged && sym.iterations < 200,
            "it={} err={}",
            sym.iterations,
            sym.marginal_error
        );
        assert_eq!(sym.f, sym.g);
        // Perturb b slightly: no longer symmetric, alternating scheme, honest flag.
        let b = [a[0] + 1e-4, a[1] - 1e-4];
        let asym = sinkhorn(&a, &b, &c, &opts).unwrap();
        assert!(
            !asym.converged,
            "expected a reported stall, got err={}",
            asym.marginal_error
        );
        assert!(asym.marginal_error < 1e-2, "err={}", asym.marginal_error); // stalled, not diverged
                                                                            // Non-symmetric cost with a = b must not be routed.
        let mut c2 = c.clone();
        c2[1] += 0.5;
        let r = sinkhorn(
            &a,
            &a,
            &c2,
            &SinkhornOptions {
                reg: 1.0,
                ..opts.clone()
            },
        )
        .unwrap();
        assert_ne!(r.f, r.g);
        assert!(!is_symmetric(&c2, 2) && is_symmetric(&c, 2));
    }

    #[test]
    fn rejects_mass_mismatch_and_bad_reg() {
        let c = [0.0, 1.0, 1.0, 0.0];
        assert!(sinkhorn(&[0.5, 0.5], &[0.3, 0.3], &c, &SinkhornOptions::default()).is_err());
        assert!(sinkhorn(
            &[0.5, 0.5],
            &[0.5, 0.5],
            &c,
            &SinkhornOptions {
                reg: 0.0,
                ..Default::default()
            }
        )
        .is_err());
    }
}
