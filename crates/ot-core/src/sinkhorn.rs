//! Entropic optimal transport (Sinkhorn) — dense CPU reference.
//!
//! Problem: `min_P ⟨P, C⟩ + ε KL(P | a ⊗ b)` s.t. `P 1 = a`, `Pᵀ 1 = b`
//! (Cuturi 2013, *Sinkhorn Distances*, NIPS; arXiv:1306.0895).
//!
//! The fixed point is written with dual potentials `f ∈ ℝⁿ`, `g ∈ ℝᵐ`:
//!
//! ```text
//! f_i ← −ε · LSE_j [ log b_j + (g_j − C_ij)/ε ]
//! g_j ← −ε · LSE_i [ log a_i + (f_i − C_ij)/ε ]
//! P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)
//! ```
//!
//! **Default ([`Method::SinkhornStabilized`]): stabilised kernel scaling.** Following
//! Schmitzer 2019 (*Stabilized Sparse Scaling Algorithms for Entropy
//! Regularized Transport Problems*, SIAM J. Sci. Comput. 41(3),
//! arXiv:1610.06519, Alg. 2), the potentials are split as `f = f̂ + ε ln u`
//! and the updates above become `u ← 1/(K̂ (b∘v))`, `v ← 1/(K̂ᵀ (a∘u))` on the
//! stabilised kernel `K̂_ij = exp((f̂_i + ĝ_j − C_ij)/ε)` (see
//! the private module `kernel`). This is the same iteration as the log-domain one, but a
//! sweep is two mat-vecs instead of `2nm` exponentials, and the row marginal
//! error `Σ_i a_i |u_i (K̂ b∘v)_i − 1|` falls out of the row update, so it is
//! screened after **every** sweep at no extra cost. A candidate stop is
//! checked against the full two-marginal residual before it is accepted.
//! Scalings are absorbed into
//! `f̂, ĝ` (and `K̂` rebuilt) at every ε level and whenever they leave
//! `[1/τ, τ]`; a sweep in which a row or column of `K̂` vanishes is redone in
//! the log domain. Safe for any ε > 0.
//!
//! **Log-domain iterations** (the stabilised form of Schmitzer 2019 and
//! Feydy et al. 2019, *Interpolating between Optimal Transport and MMD using
//! Sinkhorn Divergences*, AISTATS, arXiv:1810.08278) are the fallback above
//! and the fallback of [`Method::SinkhornKnopp`], the classical multiplicative form
//! (`u = a ./ K v` on `K = exp(−C/ε)`) without stabilisation.
//!
//! **ε-scaling** (Schmitzer 2019 §3; Kosowsky & Yuille 1994): start at
//! `ε₀ = max C` and geometrically decrease to the target, warm-starting the
//! potentials, which reduces the iteration count at small ε.
//!
//! [`sinkhorn_divergence`] returns half the **Sinkhorn loss** [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018).
//! Each term in `OT_ε(α,β) − ½ OT_ε(α,α) − ½ OT_ε(β,β)` uses the sharp
//! Sinkhorn cost `⟨P, C⟩` of the entropic plan (POT's `sinkhorn2`).
//! Symmetric terms use the symmetric fixed-point
//! iteration `f ← ½(f + T(f))`, which on the kernel is `u ← √(u / K̂(a∘u))`.

use crate::fastmath::{self, ExpK};
use crate::kernel::{self, Kernel};
use crate::relax::{self, Relax};
use crate::util::{check_balanced, check_cost, check_tolerance, check_weights, safe_ln};
use crate::OtError;
use std::cell::OnceCell;

#[cfg(test)]
thread_local! {
    static PLAN_STATS_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How the Sinkhorn iterations are carried out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Stabilized Sinkhorn scaling with absorption into the potentials and a log-domain fallback. This is the default.
    SinkhornStabilized,
    /// Sinkhorn–Knopp multiplicative scaling of exp(−C/ε), with optional overrelaxation and a log-domain fallback for a vanishing kernel row or column.
    SinkhornKnopp,
}

/// Solver options.
#[derive(Clone, Debug)]
pub struct SinkhornOptions {
    /// Entropic regularisation ε > 0 (in cost units).
    pub reg: f64,
    /// Maximum number of full (f,g) sweeps at the final ε.
    pub max_iter: usize,
    /// Stop when the reported L¹ violation `‖P1 − a‖₁ + ‖Pᵀ1 − b‖₁` is at most this.
    pub tol: f64,
    /// Iteration scheme.
    pub method: Method,
    /// Use ε-scaling: geometric schedule from `max(C)` down to `reg` with this
    /// ratio per step (`0 < ratio < 1`). `None` disables scaling.
    pub epsilon_scaling: Option<f64>,
    /// Log-domain sweeps (the fallback of [`Method::SinkhornKnopp`] on a vanishing
    /// kernel row or column): check convergence every `check_every` sweeps
    /// (the screen costs a pass over the cost). Kernel sweeps of both methods
    /// screen every sweep for free. Both methods check candidate stops
    /// against the full reported residual.
    pub check_every: usize,
    /// Over-relax the scaling updates at the target ε with a monotone
    /// safeguard and an adaptive ω (see the private module `relax`), for both
    /// methods. Same fixed point and stopping rule; fewer sweeps. Default `true`.
    pub overrelaxation: bool,
}

impl Default for SinkhornOptions {
    fn default() -> Self {
        Self {
            reg: 0.1,
            max_iter: 10_000,
            tol: 1e-9,
            method: Method::SinkhornStabilized,
            epsilon_scaling: Some(0.5),
            check_every: 10,
            overrelaxation: true,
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
    /// Generalized KL dual at the returned potentials, including the
    /// reference mass: ⟨a,f⟩ + ⟨b,g⟩ − ε(ΣP − Σa·Σb), with
    /// `P` from [`sinkhorn_plan`]. See Feydy et al. (8–9) and Séjourné et al. (7).
    pub dual_value: f64,
    /// Final L¹ violation of [`Self::plan`], with sequential row/column sums.
    pub marginal_error: f64,
    /// Total sweeps performed (all ε levels).
    pub iterations: usize,
    /// Whether `marginal_error ≤ tol` at the final ε, with a finite
    /// `transport_cost` and `dual_value` (a cost that overflows is not a
    /// result).
    pub converged: bool,
}

impl SinkhornResult {
    /// Materialise the dense plan `P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)`
    /// ([`plan_from_potentials`]; an [`OtError::Shape`] when `a`, `b` or
    /// `cost` do not have the lengths of this result's potentials).
    pub fn plan(&self, a: &[f64], b: &[f64], cost: &[f64], reg: f64) -> Result<Vec<f64>, OtError> {
        plan_from_potentials(a, b, cost, &self.f, &self.g, reg)
    }
}

/// The dense plan `P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)` defined by
/// potentials `f` (n), `g` (m) in the convention of every solver here, with
/// the vectorised `exp` (the private module `fastmath`). Shapes: `f` must have
/// the length n of `a`, `g` the length m of `b`, and `cost` n·m entries, else
/// [`OtError::Shape`] names the first that does not (`f`, `g`, then `cost`).
/// The values are not checked: an entry is `+∞` where it overflows, for
/// potentials too large for this cost and `reg`.
pub fn plan_from_potentials(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    f: &[f64],
    g: &[f64],
    reg: f64,
) -> Result<Vec<f64>, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(10);
    check_plan_shapes(a, b, cost, f, g)?;
    Ok(assemble_plan(a, b, cost, f, g, reg))
}

// Both public entry points check shapes first. The checked entry point
// additionally validates the inputs before allocating and the plan after.
fn assemble_plan(a: &[f64], b: &[f64], cost: &[f64], f: &[f64], g: &[f64], reg: f64) -> Vec<f64> {
    let m = b.len();
    let inv = 1.0 / reg;
    let ek = ExpK::new();
    let mut p = memory_phase::capacity_repeat!(
        0.0,
        a.len().saturating_mul(m),
        (a.len()) as u64 * (m) as u64
    );
    for (((out, row), &ai), &fi) in p
        .chunks_exact_mut(m)
        .zip(cost.chunks_exact(m))
        .zip(a)
        .zip(f)
    {
        for (((o, &c), &bj), &gj) in out.iter_mut().zip(row).zip(b).zip(g) {
            *o = weighted_exp(ai * bj, (fi + gj - c) * inv, &ek);
        }
    }
    p
}

/// The shapes [`plan_from_potentials`] needs: `f` of the length of `a`, `g`
/// of the length of `b`, `cost` of `n · m` entries (checked in this order).
fn check_plan_shapes(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    f: &[f64],
    g: &[f64],
) -> Result<(), OtError> {
    let m = b.len();
    for (v, len, what) in [(f, a.len(), "f"), (g, m, "g")] {
        if v.len() != len {
            return Err(OtError::Shape {
                expected: len as u64,
                got: v.len(),
                what,
            });
        }
    }
    if cost.len() as u64 != crate::matrix_len(a.len(), m) {
        return Err(OtError::Shape {
            expected: crate::matrix_len(a.len(), m),
            got: cost.len(),
            what: "cost",
        });
    }
    Ok(())
}

/// The dense plan `P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)` of
/// [`plan_from_potentials`], with the checks of the solvers and a refusal of
/// a plan that overflows: npm's `sinkhornPlan` and Python's `sinkhorn_plan`.
///
/// In this order: the shapes of `f`, `g` and `cost` ([`OtError::Shape`]),
/// `reg` positive and finite ([`check_reg`](crate::check_reg)), the entries
/// of `a` and `b` finite and non-negative ([`OtError::InvalidWeights`]; a
/// zero sum is allowed here), then the plan. A plan entry that is not
/// finite is refused: [`OtError::InvalidEntry`] when `f_i` or `g_j` is not
/// finite, [`OtError::InvalidCost`] when `C_ij` is not, and otherwise
/// [`OtError::Unrepresentable`]: finite potentials too large for this cost
/// and `reg` (such as `f = [1e300, 0]`); pass the potentials of a solve of
/// this problem. A non-finite `f_i`, `g_j` or `C_ij` whose entry is zero (a
/// zero weight, or `C_ij = +∞`) is not refused. The values are those of
/// [`plan_from_potentials`], bit for bit.
pub fn sinkhorn_plan(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    f: &[f64],
    g: &[f64],
    reg: f64,
) -> Result<Vec<f64>, OtError> {
    check_plan_shapes(a, b, cost, f, g)?;
    kernel::check_reg(reg)?;
    for (w, what) in [(a, "a"), (b, "b")] {
        if w.iter().any(|&x| !(x >= 0.0 && x.is_finite())) {
            return Err(OtError::InvalidWeights(what));
        }
    }
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(10);
    let plan = assemble_plan(a, b, cost, f, g, reg);
    if let Some(k) = plan.iter().position(|p| !p.is_finite()) {
        // Found only here, so that a plan that is finite costs no extra pass.
        let (i, j) = (k / b.len(), k % b.len());
        for (v, at, what) in [(f, i, "f"), (g, j, "g")] {
            if !v[at].is_finite() {
                return Err(OtError::InvalidEntry {
                    what,
                    index: at as u64,
                    value: v[at],
                    valid: "finite",
                });
            }
        }
        if !cost[k].is_finite() {
            return Err(OtError::InvalidCost);
        }
        // With finite inputs an entry is not finite only where it overflows.
        return Err(OtError::Unrepresentable(
            "a plan entry a_i b_j exp((f_i + g_j − M_ij) / reg) overflows: \
             f and g are too large for this M and reg (pass the potentials of a solve of this problem)",
        ));
    }
    Ok(plan)
}

/// `w · exp(x)`, and exactly zero for `w = 0`: a plan entry of a zero-weight
/// point is zero even where `exp(x)` overflows (`0 · ∞` would be NaN).
#[inline]
fn weighted_exp(w: f64, x: f64, ek: &ExpK) -> f64 {
    let p = w * ek.exp(x);
    if w == 0.0 {
        0.0
    } else {
        p
    }
}

/// `reg` must be positive and finite, `tol` finite and non-negative; an
/// ε-scaling ratio must lie in (0, 1) (its schedule is capped when it is
/// built, [`kernel::MAX_LEVELS`]).
fn check_reg_and_scaling(opts: &SinkhornOptions) -> Result<(), OtError> {
    check_tolerance(opts.tol)?;
    kernel::check_reg(opts.reg)?;
    kernel::check_ratio(opts.epsilon_scaling)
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
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(11);
    let n = a.len();
    let m = b.len();
    let sa = check_weights(a, "a")?;
    let sb = check_weights(b, "b")?;
    check_balanced(sa, sb)?;
    check_cost(cost, n, m)?;
    check_reg_and_scaling(opts)?;
    // Symmetric problem (a = b, C = Cᵀ): the alternating scheme converges at
    // rate 1 − O(e^{−max C/ε}) and can stall for decoupled inputs, while the
    // averaged fixed point of Feydy et al. 2019 converges fast. Detect and route.
    if n == m && a == b && is_symmetric(cost, n) {
        return symmetric_sinkhorn(a, cost, opts);
    }
    let state = LogState::new(a, b, cost);
    // With over-relaxed sweeps, ε-scaling's warm starts usually only pay off
    // when the cost spread is large against ε (see `kernel::SCALING_SPREAD`);
    // `fallback` is the schedule to restart on if the single level stalls.
    let relaxed = opts.method == Method::SinkhornStabilized && opts.overrelaxation;
    let (schedule, fallback) = kernel::schedule_for(cost, opts.reg, opts.epsilon_scaling, relaxed)?;
    let mut f = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
    let mut g = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
    // The full residual is authoritative, including for zero tolerance and
    // zero budget. Cheap in-loop estimates only trigger its certification.
    let (iterations, transport_cost, marginal_error, mass) = match opts.method {
        Method::SinkhornStabilized => {
            let mut s = Scaling::new(&state);
            let watch = fallback.is_some().then(kernel::Progress::new);
            let mut result = s.run(&mut f, &mut g, &schedule, opts, None, watch);
            if let (true, Some(full)) = (result.stalled, fallback) {
                // The cold start stalled: start again from zero on the ε
                // schedule, with the sweeps left of the target level's budget.
                s.reset(&mut f, &mut g);
                let rest = SinkhornOptions {
                    max_iter: opts.max_iter - result.iterations,
                    ..opts.clone()
                };
                let spent = result.iterations;
                result = s.run(&mut f, &mut g, &full, &rest, None, None);
                result.iterations += spent;
            }
            let (tc, err, mass) = result.statistics.expect("kernel statistics requested");
            s.absorb(&mut f, &mut g, opts.reg);
            (result.iterations, tc, err, mass)
        }
        Method::SinkhornKnopp => {
            let (it, _) = state.run_dense(&mut f, &mut g, &schedule, opts);
            let (tc, err, mass) = state.cost_and_marginal_error(&f, &g, opts.reg);
            (it, tc, err, mass)
        }
    };
    let dual = fastmath::dot(&f, a) + fastmath::dot(&g, b) - opts.reg * (mass - sa * sb);
    Ok(SinkhornResult {
        f,
        g,
        transport_cost,
        dual_value: dual,
        marginal_error,
        iterations,
        converged: marginal_error <= opts.tol && transport_cost.is_finite() && dual.is_finite(),
    })
}

/// Half the Sinkhorn loss [6](https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018) for point clouds with a supplied cost
/// function via the three cost matrices `C_xy` (n×m), `C_xx` (n×n), `C_yy` (m×m).
///
/// Returns `(W̄_{c,ε}/2, OT_ε(α,β), OT_ε(α,α), OT_ε(β,β))` where each
/// `OT_ε` is the sharp Sinkhorn cost `⟨P, C⟩` of the entropic plan,
/// matching POT's `sinkhorn2`. The divergence built from potential sums is
/// available via [`sinkhorn_divergence_dual`]; the same values with whether
/// the three solves converged via [`sinkhorn_divergence_detailed`].
pub fn sinkhorn_divergence(
    a: &[f64],
    b: &[f64],
    c_xy: &[f64],
    c_xx: &[f64],
    c_yy: &[f64],
    opts: &SinkhornOptions,
) -> Result<(f64, f64, f64, f64), OtError> {
    let r = sinkhorn_divergence_detailed(a, b, c_xy, c_xx, c_yy, opts)?;
    Ok((r.divergence, r.cost_xy, r.cost_xx, r.cost_yy))
}

/// Half the Sinkhorn loss with the status of its three solves
/// ([`sinkhorn_divergence_detailed`]): npm's `SinkhornDivergenceResult`.
#[derive(Clone, Debug, PartialEq)]
pub struct SinkhornDivergenceResult {
    /// `W̄_{c,ε}/2 = cost_xy − ½ (cost_xx + cost_yy)`.
    pub divergence: f64,
    /// `OT_ε(α, β)`: the transport cost of the plan between `a` and `b`.
    pub cost_xy: f64,
    /// `OT_ε(α, α)`: the transport cost of the symmetric solve of `a`.
    pub cost_xx: f64,
    /// `OT_ε(β, β)`: the transport cost of the symmetric solve of `b`.
    pub cost_yy: f64,
    /// Whether all three solves converged and `divergence` is finite.
    pub converged: bool,
    /// The largest marginal error of the three solves; NaN when any is NaN.
    pub marginal_error: f64,
    /// The sweeps of the three solves, summed.
    pub iterations: usize,
}

/// Which solve of [`sinkhorn_divergence_detailed`] an error comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DivergenceTerm {
    /// `OT_ε(α, β)`, solved by [`sinkhorn`] on `a`, `b` and `c_xy`.
    Xy,
    /// `OT_ε(α, α)`, solved by [`symmetric_sinkhorn`] on `a` and `c_xx`.
    Xx,
    /// `OT_ε(β, β)`, solved by [`symmetric_sinkhorn`] on `b` and `c_yy`; its
    /// error calls them `a` and `cost`, the arguments of that function.
    Yy,
}

impl DivergenceTerm {
    /// The cost matrix of this solve, as [`sinkhorn_divergence_detailed`]
    /// names it: `c_xy`, `c_xx` or `c_yy`.
    pub fn cost(self) -> &'static str {
        match self {
            DivergenceTerm::Xy => "c_xy",
            DivergenceTerm::Xx => "c_xx",
            DivergenceTerm::Yy => "c_yy",
        }
    }
}

/// An error of [`sinkhorn_divergence_detailed`]: the solve it comes from and
/// that solve's error. `?` turns it into the [`OtError`] alone.
#[derive(Clone, Debug, PartialEq)]
pub struct DivergenceError {
    /// The solve that failed.
    pub term: DivergenceTerm,
    /// Its error, in the names of the function that solved it.
    pub error: OtError,
}

impl core::fmt::Display for DivergenceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "the solve with {}: {}", self.term.cost(), self.error)
    }
}

impl std::error::Error for DivergenceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

impl From<DivergenceError> for OtError {
    fn from(e: DivergenceError) -> Self {
        e.error
    }
}

/// [`sinkhorn_divergence`] with the status of its three solves: npm's
/// `sinkhornDivergence` and Python's `sinkhorn_divergence`.
///
/// Solves `OT_ε(α, β)` with [`sinkhorn`], then `OT_ε(α, α)` and
/// `OT_ε(β, β)` with [`symmetric_sinkhorn`], all with `opts`, and stops at
/// the first that fails, naming it in the [`DivergenceError`]. The result's
/// `converged` is `true` only when all three converged and the divergence is
/// finite, `marginal_error` is the largest of the three (NaN when any is
/// NaN, so that `converged` implies `marginal_error <= tol`), `iterations`
/// their sum. The costs and the divergence are those of
/// [`sinkhorn_divergence`], bit for bit.
pub fn sinkhorn_divergence_detailed(
    a: &[f64],
    b: &[f64],
    c_xy: &[f64],
    c_xx: &[f64],
    c_yy: &[f64],
    opts: &SinkhornOptions,
) -> Result<SinkhornDivergenceResult, DivergenceError> {
    let at = |term| move |error| DivergenceError { term, error };
    let xy = sinkhorn(a, b, c_xy, opts).map_err(at(DivergenceTerm::Xy))?;
    let xx = symmetric_sinkhorn(a, c_xx, opts).map_err(at(DivergenceTerm::Xx))?;
    let yy = symmetric_sinkhorn(b, c_yy, opts).map_err(at(DivergenceTerm::Yy))?;
    // `f64::max` drops a NaN operand; a NaN residual must stay visible.
    let errors = [xy.marginal_error, xx.marginal_error, yy.marginal_error];
    let marginal_error = if errors.iter().any(|e| e.is_nan()) {
        f64::NAN
    } else {
        errors.into_iter().fold(0.0, f64::max)
    };
    let divergence = xy.transport_cost - 0.5 * (xx.transport_cost + yy.transport_cost);
    Ok(SinkhornDivergenceResult {
        divergence,
        cost_xy: xy.transport_cost,
        cost_xx: xx.transport_cost,
        cost_yy: yy.transport_cost,
        // a divergence that overflows is not a result, as a cost is not
        converged: xy.converged && xx.converged && yy.converged && divergence.is_finite(),
        marginal_error,
        iterations: xy.iterations + xx.iterations + yy.iterations,
    })
}

/// Returns `xy − ½(xx + yy)` using the three generalized KL dual values.
/// For probability measures at convergence this gives the Sinkhorn divergence
/// [5](https://topolab.ai/ot/docs/references/#feydy-et-al-2019).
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
    let value = xy.dual_value - (0.5 * xx.dual_value + 0.5 * yy.dual_value);
    if [xy.dual_value, xx.dual_value, yy.dual_value, value]
        .iter()
        .all(|x| x.is_finite())
    {
        Ok(value)
    } else {
        Err(OtError::Unrepresentable(
            "nonfinite Sinkhorn dual divergence or component",
        ))
    }
}

/// Symmetric problem `OT_ε(α, α)` solved with the averaged fixed point
/// `f ← ½ (f + T_ε(f))` (Feydy et al. 2019 §3.2), which converges where the
/// plain alternating scheme oscillates. Returns a result with `g = f`.
pub fn symmetric_sinkhorn(
    a: &[f64],
    cost: &[f64],
    opts: &SinkhornOptions,
) -> Result<SinkhornResult, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(11);
    let n = a.len();
    let sa = check_weights(a, "a")?;
    check_cost(cost, n, n)?;
    check_reg_and_scaling(opts)?;
    let state = LogState::new(a, a, cost);
    let schedule = kernel::schedule(cost, opts.reg, opts.epsilon_scaling)?;
    let mut f = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
    let mut s = SymScaling::new(&state);
    let result = s.run(&mut f, &schedule, opts);
    let (transport_cost, marginal_error, mass) =
        result.statistics.expect("kernel statistics requested");
    kernel::absorb(&mut f, &mut s.u, opts.reg);
    let dual = 2.0 * fastmath::dot(&f, a) - opts.reg * (mass - sa * sa);
    Ok(SinkhornResult {
        g: f.clone(),
        f,
        transport_cost,
        dual_value: dual,
        marginal_error,
        iterations: result.iterations,
        converged: marginal_error <= opts.tol && transport_cost.is_finite() && dual.is_finite(),
    })
}

/// Balanced kernel scaling at the single level `opts.reg`, warm-started from
/// `(f, g)` and without the symmetric routing of [`sinkhorn`]. Writes the
/// plan `P_ij = a_i u_i K̂_ij v_j b_j` into `plan` (no `exp` pass) and leaves
/// the final potentials in `(f, g)`. Inputs must already be validated. Used
/// by Gromov–Wasserstein, whose cost moves little between outer steps.
pub(crate) fn scaling_plan_warm(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    opts: &SinkhornOptions,
    f: &mut [f64],
    g: &mut [f64],
    plan: &mut [f64],
) -> (usize, bool) {
    let state = LogState::new(a, b, cost);
    let mut s = Scaling::new(&state);
    // Certify the same materialized arithmetic that the caller receives.
    let result = s.run(f, g, &[opts.reg], opts, Some(plan), None);
    s.absorb(f, g, opts.reg);
    (result.iterations, result.converged)
}

/// Coarse ε levels run at most this many sweeps (they only warm-start the next).
const LEVEL_BUDGET: usize = 50;

/// A coarse ε level is a warm start, not a solve: it stops once its marginal
/// error is below `10⁻³` of the mass (or `tol`, if that is looser). Halving ε
/// then costs no exponentials ([`Kernel::halve_eps`]), so a level costs about
/// two sweeps when the potentials are already close.
fn coarse_tol(a: &[f64], tol: f64) -> f64 {
    tol.max(1e-3 * a.iter().sum::<f64>())
}

/// `(⟨P, C⟩, ‖P1 − a‖₁ + ‖Pᵀ1 − b‖₁, Σ P)` for `P_ij = a_i u_i K̂_ij v_j b_j`,
/// without materialising `P` and without any `exp`. `w`, `col` are scratch (m).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_stats(
    k: &Kernel,
    cost: &[f64],
    a: &[f64],
    u: &[f64],
    b: &[f64],
    v: &[f64],
    w: &mut [f64],
    col: &mut [f64],
) -> (f64, f64, f64) {
    #[cfg(test)]
    PLAN_STATS_EVALUATIONS.with(|count| count.set(count.get() + 1));
    let m = b.len();
    for ((x, &bj), &vj) in w.iter_mut().zip(b).zip(v) {
        *x = bj * vj;
    }
    for x in col.iter_mut() {
        *x = 0.0;
    }
    let (w, col) = (&w[..m], &mut col[..m]);
    let mut tc = 0.0;
    let mut err = 0.0;
    let mut mass = 0.0;
    for i in 0..a.len() {
        // the row of a zero weight is 0 and adds nothing, also where K̂
        // saturates against a weight above 1 (0 · ∞ would be NaN)
        if a[i] == 0.0 {
            continue;
        }
        let au = a[i] * u[i];
        let row = k.row(i);
        let c = &cost[i * m..(i + 1) * m];
        // P_i· = au · (K̂_i· ∘ w): row sum, cost and column sums in one pass.
        let mut rs = [0.0f64; 4];
        let mut rc = [0.0f64; 4];
        let mut kc = row.chunks_exact(4);
        let mut wc = w.chunks_exact(4);
        let mut cc = c.chunks_exact(4);
        let mut oc = col.chunks_exact_mut(4);
        for (((kk, ww), cv), o) in (&mut kc).zip(&mut wc).zip(&mut cc).zip(&mut oc) {
            for l in 0..4 {
                let p = au * (kk[l] * ww[l]);
                rs[l] += p;
                rc[l] += p * cv[l];
                o[l] += p;
            }
        }
        let mut r1 = (rs[0] + rs[1]) + (rs[2] + rs[3]);
        let mut c1 = (rc[0] + rc[1]) + (rc[2] + rc[3]);
        for (((&kk, &ww), &cv), o) in kc
            .remainder()
            .iter()
            .zip(wc.remainder())
            .zip(cc.remainder())
            .zip(oc.into_remainder())
        {
            let p = au * (kk * ww);
            r1 += p;
            c1 += p * cv;
            *o += p;
        }
        tc += c1;
        mass += r1;
        err += (r1 - a[i]).abs();
    }
    for j in 0..m {
        err += (col[j] - b[j]).abs();
    }
    (tc, err, mass)
}

type PlanStatistics = (f64, f64, f64);

/// Statistics belong only to the final iterate that passed the marginal-error check. They travel with
/// the run result, rather than being cached across mutable scaling states.
#[derive(Default)]
struct ScalingResult {
    iterations: usize,
    converged: bool,
    statistics: Option<PlanStatistics>,
    /// The target level stopped because its [`kernel::Progress`] test failed
    /// (no statistics then; the caller restarts on the ε schedule).
    stalled: bool,
}

/// Balanced scaling iterations on the stabilised kernel.
struct Scaling<'s, 'a> {
    p: &'s LogState<'a>,
    k: Kernel,
    u: Vec<f64>,
    v: Vec<f64>,
    unew: Vec<f64>,
    t: Vec<f64>,
    bv: Vec<f64>,
}

impl<'s, 'a> Scaling<'s, 'a> {
    fn new(p: &'s LogState<'a>) -> Self {
        let (n, m) = (p.n, p.m);
        Self {
            p,
            k: Kernel::new(n, m),
            u: memory_phase::capacity_repeat!(1.0, n, (n) as u64),
            v: memory_phase::capacity_repeat!(1.0, m, (m) as u64),
            unew: memory_phase::capacity_repeat!(1.0, n, (n) as u64),
            t: memory_phase::capacity_repeat!(0.0, m, (m) as u64),
            bv: memory_phase::capacity_repeat!(0.0, m, (m) as u64),
        }
    }

    fn absorb(&mut self, f: &mut [f64], g: &mut [f64], eps: f64) {
        kernel::absorb(f, &mut self.u, eps);
        kernel::absorb(g, &mut self.v, eps);
    }

    /// Back to the cold start: zero potentials, unit scalings.
    fn reset(&mut self, f: &mut [f64], g: &mut [f64]) {
        f.fill(0.0);
        g.fill(0.0);
        self.u.fill(1.0);
        self.v.fill(1.0);
    }

    fn rebuild(&mut self, f: &[f64], g: &[f64], eps: f64) {
        self.k.build(self.p.cost, f, g, eps, &mut self.bv);
    }

    fn set_bv(&mut self) {
        for ((x, &bj), &vj) in self.bv.iter_mut().zip(self.p.b).zip(&self.v) {
            *x = bj * vj;
        }
    }

    /// One fused sweep: `unew = 1/(K̂ (b∘v))` (relaxed by `omega`, see
    /// [`crate::relax`]), `t = K̂ᵀ (a∘unew)`. Returns the row-marginal error of
    /// the incoming iterate `(u, v)` and whether every row and column sum was
    /// positive and finite.
    fn sweep(&mut self, omega: f64) -> (f64, bool) {
        self.set_bv();
        let a = self.p.a;
        let u = &self.u;
        let unew = &mut self.unew;
        let mut err = 0.0;
        let ek = ExpK::new();
        let rows_ok = self.k.fused(&self.bv, &mut self.t, |i, s| {
            if !(s > 0.0 && s.is_finite()) {
                return None;
            }
            if a[i] > 0.0 {
                err += a[i] * (u[i] * s - 1.0).abs();
            }
            let un = relax::step(u[i], s, omega, &ek);
            unew[i] = un;
            Some(a[i] * un)
        });
        let ok = rows_ok && self.t.iter().all(|&x| x > 0.0 && x.is_finite());
        (err, ok)
    }

    /// Accept the sweep: `u ← unew`, `v ← 1/t` (relaxed by `omega`). Returns
    /// `max_j |v_new/v − 1|` and the column-marginal error
    /// `Σ_j b_j |v_new,j t_j − 1|` of the new iterate (zero up to rounding
    /// for plain steps). The relative change is zero when `TRACK_DELTA` is
    /// false: only coarse epsilon levels use it as a stopping criterion.
    fn accept<const TRACK_DELTA: bool>(&mut self, omega: f64) -> (f64, f64) {
        self.u.copy_from_slice(&self.unew);
        let b = self.p.b;
        let ek = ExpK::new();
        let mut delta = 0.0_f64;
        let mut col_err = 0.0;
        for ((v, &t), &bj) in self.v.iter_mut().zip(&self.t).zip(b) {
            let nv = relax::step(*v, t, omega, &ek);
            if TRACK_DELTA {
                delta = delta.max((nv / *v - 1.0).abs());
            }
            if bj > 0.0 {
                col_err += bj * (nv * t - 1.0).abs();
            }
            *v = nv;
        }
        (delta, col_err)
    }

    /// A kernel row or column vanished: absorb, do this sweep in the log
    /// domain, rebuild. Returns `max_j |Δg_j| / ε`.
    fn log_sweep(&mut self, f: &mut [f64], g: &mut [f64], eps: f64) -> f64 {
        self.absorb(f, g, eps);
        let gnew = self.p.log_sweep(f, g, eps);
        let mut delta = 0.0_f64;
        for (x, &y) in g.iter().zip(&gnew) {
            delta = delta.max((y - x).abs());
        }
        g.copy_from_slice(&gnew);
        self.rebuild(f, g, eps);
        delta / eps
    }

    fn run(
        &mut self,
        f: &mut [f64],
        g: &mut [f64],
        schedule: &[f64],
        opts: &SinkhornOptions,
        mut plan: Option<&mut [f64]>,
        mut progress: Option<kernel::Progress>,
    ) -> ScalingResult {
        let n_levels = schedule.len();
        let coarse_tol = coarse_tol(self.p.a, opts.tol);
        let mut result = ScalingResult::default();
        let mut prev = schedule[0];
        for (li, &eps) in schedule.iter().enumerate() {
            let last = li + 1 == n_levels;
            let budget = if last {
                opts.max_iter
            } else {
                opts.max_iter.min(LEVEL_BUDGET)
            };
            if li > 0 && !last && eps == 0.5 * prev {
                self.k.halve_eps(&self.u, &self.v);
                self.absorb(f, g, prev);
            } else {
                self.absorb(f, g, prev);
                self.rebuild(f, g, eps);
            }
            prev = eps;
            let mut it = 0;
            let mut hit = false;
            // Over-relaxation at the target level only; coarse levels are
            // warm starts of a few sweeps each.
            let mut relax = opts.overrelaxation.then(Relax::new);
            // Column error of the current iterate: unknown at a level start,
            // exact (zero) after a log-domain sweep, else from `accept`.
            let mut col_err = f64::INFINITY;
            while it < budget {
                let omega = relax.as_ref().map_or(1.0, Relax::omega);
                let (row_err, ok) = self.sweep(omega);
                let err = row_err + col_err;
                if last && it > 0 && ok && err <= opts.tol {
                    let (error, statistics) = self.certify(plan.as_deref_mut(), f, g, eps);
                    if error <= opts.tol {
                        result.statistics = statistics;
                        hit = true;
                        break;
                    }
                    // Certification used t as column-sum scratch. Restore the
                    // proposed update before accepting this uncertified sweep.
                    let _ = self.sweep(omega);
                }
                if let Some(r) = relax.as_mut() {
                    r.observe(err);
                }
                // A coarse level's first sweep knows only the row error (the
                // kernel changed with ε); that is the warm-start test there.
                let coarse = ok && (if it == 0 { row_err } else { err }) <= coarse_tol;
                let delta = if ok {
                    // Relative scaling changes only stop coarse warm-start
                    // levels. At the target level the marginal error decides.
                    let (d, ce) = if last {
                        self.accept::<false>(omega)
                    } else {
                        self.accept::<true>(omega)
                    };
                    col_err = ce;
                    d
                } else {
                    col_err = 0.0;
                    self.log_sweep(f, g, eps)
                };
                it += 1;
                if !last && (coarse || delta < 1e-9) {
                    break;
                }
                // A stall at the end of the budget is an ordinary exhausted run.
                if last && it < budget && progress.as_mut().is_some_and(|p| p.stalled(err)) {
                    result.stalled = true;
                    break;
                }
                if kernel::out_of_range(&self.u) || kernel::out_of_range(&self.v) {
                    self.absorb(f, g, eps);
                    self.rebuild(f, g, eps);
                }
            }
            result.iterations += it;
            if last && !result.stalled {
                // Includes a feasible initial iterate with a zero budget.
                result.converged = hit;
                if !hit {
                    let (error, statistics) = self.certify(plan.as_deref_mut(), f, g, eps);
                    result.converged = error <= opts.tol;
                    result.statistics = statistics;
                }
            }
        }
        result
    }

    /// Full residual in the arithmetic of this consumer's returned result.
    /// When a plan is requested, write it here so an unchecked materialized
    /// plan resumes iteration rather than only changing the final status.
    fn certify(
        &mut self,
        plan: Option<&mut [f64]>,
        f: &[f64],
        g: &[f64],
        eps: f64,
    ) -> (f64, Option<PlanStatistics>) {
        let Some(plan) = plan else {
            let statistics = self.plan_stats(f, g, eps);
            return (statistics.1, Some(statistics));
        };
        self.set_bv();
        self.t.fill(0.0);
        let mut error = 0.0;
        for (i, out) in plan.chunks_exact_mut(self.p.m).enumerate() {
            let au = self.p.a[i] * self.u[i];
            let mut row_sum = 0.0;
            for (((out, &k), &w), col) in out
                .iter_mut()
                .zip(self.k.row(i))
                .zip(&self.bv)
                .zip(&mut self.t)
            {
                let p = au * k * w;
                *out = p;
                row_sum += p;
                *col += p;
            }
            error += (row_sum - self.p.a[i]).abs();
        }
        for (&col, &bj) in self.t.iter().zip(self.p.b) {
            error += (col - bj).abs();
        }
        (error, None)
    }

    fn plan_stats(&mut self, f: &[f64], g: &[f64], eps: f64) -> PlanStatistics {
        // Retain the established kernel cost arithmetic (pinned by the oracle
        // corpus); only feasibility must use the exported plan representation.
        let (cost, _, _) = plan_stats(
            &self.k,
            self.p.cost,
            self.p.a,
            &self.u,
            self.p.b,
            &self.v,
            &mut self.bv,
            &mut self.t,
        );
        // Preview the final absorption without changing the live iterate.
        // A failed certificate must leave the proposed update available.
        for ((out, &gj), &vj) in self.bv.iter_mut().zip(g).zip(&self.v) {
            *out = absorbed_potential(gj, vj, eps);
        }
        let (_, error, mass) = self.p.potential_statistics(
            f.iter()
                .zip(&self.u)
                .map(|(&fi, &ui)| absorbed_potential(fi, ui, eps)),
            &self.bv,
            eps,
            &mut self.t,
        );
        (cost, error, mass)
    }
}

/// Symmetric averaged iterations `u ← √(u / K̂(a∘u))` on the stabilised kernel.
struct SymScaling<'s, 'a> {
    p: &'s LogState<'a>,
    k: Kernel,
    u: Vec<f64>,
    unew: Vec<f64>,
    au: Vec<f64>,
    col: Vec<f64>,
}

impl<'s, 'a> SymScaling<'s, 'a> {
    fn new(p: &'s LogState<'a>) -> Self {
        let n = p.n;
        Self {
            p,
            k: Kernel::new(n, n),
            u: memory_phase::capacity_repeat!(1.0, n, (n) as u64),
            unew: memory_phase::capacity_repeat!(1.0, n, (n) as u64),
            au: memory_phase::capacity_repeat!(0.0, n, (n) as u64),
            col: memory_phase::capacity_repeat!(0.0, n, (n) as u64),
        }
    }

    fn rebuild(&mut self, f: &[f64], eps: f64) {
        self.k.build(self.p.cost, f, f, eps, &mut self.au);
    }

    fn plan_stats(&mut self, f: &[f64], eps: f64) -> PlanStatistics {
        let (cost, _, _) = plan_stats(
            &self.k,
            self.p.cost,
            self.p.a,
            &self.u,
            self.p.a,
            &self.u,
            &mut self.au,
            &mut self.col,
        );
        for ((out, &fi), &ui) in self.au.iter_mut().zip(f).zip(&self.u) {
            *out = absorbed_potential(fi, ui, eps);
        }
        let (_, error, mass) =
            self.p
                .potential_statistics(self.au.iter().copied(), &self.au, eps, &mut self.col);
        (cost, error, mass)
    }

    fn set_au(&mut self) {
        for ((x, &ai), &ui) in self.au.iter_mut().zip(self.p.a).zip(&self.u) {
            *x = ai * ui;
        }
    }

    fn run(&mut self, f: &mut [f64], schedule: &[f64], opts: &SinkhornOptions) -> ScalingResult {
        let n_levels = schedule.len();
        let a = self.p.a;
        let coarse_tol = coarse_tol(a, opts.tol);
        let mut result = ScalingResult::default();
        let mut prev = schedule[0];
        for (li, &eps) in schedule.iter().enumerate() {
            let last = li + 1 == n_levels;
            let budget = if last {
                opts.max_iter
            } else {
                opts.max_iter.min(LEVEL_BUDGET)
            };
            if li > 0 && !last && eps == 0.5 * prev {
                self.k.halve_eps(&self.u, &self.u);
                kernel::absorb(f, &mut self.u, prev);
            } else {
                kernel::absorb(f, &mut self.u, prev);
                self.rebuild(f, eps);
            }
            prev = eps;
            let mut it = 0;
            let mut hit = false;
            while it < budget {
                self.set_au();
                let (u, unew) = (&self.u, &mut self.unew);
                let mut err = 0.0;
                let mut delta = 0.0_f64;
                let ok = self.k.rows(&self.au, |i, s| {
                    if !(s > 0.0 && s.is_finite()) {
                        return false;
                    }
                    if a[i] > 0.0 {
                        err += a[i] * (u[i] * s - 1.0).abs();
                    }
                    let nu = (u[i] / s).sqrt();
                    if !last {
                        delta = delta.max((nu / u[i] - 1.0).abs());
                    }
                    unew[i] = nu;
                    true
                });
                // The plan is symmetric: the column error equals the row error.
                let err = 2.0 * err;
                if last && it > 0 && ok && err <= opts.tol {
                    let statistics = self.plan_stats(f, eps);
                    if statistics.1 <= opts.tol {
                        result.statistics = Some(statistics);
                        hit = true;
                        break;
                    }
                }
                if ok {
                    self.u.copy_from_slice(&self.unew);
                } else {
                    // A kernel row vanished: one averaged log-domain step.
                    kernel::absorb(f, &mut self.u, eps);
                    let tf = self.p.update_f_alloc(f, eps);
                    delta = 0.0;
                    for (x, &t) in f.iter_mut().zip(&tf) {
                        let nf = 0.5 * (*x + t);
                        delta = delta.max((nf - *x).abs() / eps);
                        *x = nf;
                    }
                    self.rebuild(f, eps);
                }
                it += 1;
                if !last && ((ok && err <= coarse_tol) || delta < 1e-12) {
                    break;
                }
                if kernel::out_of_range(&self.u) {
                    kernel::absorb(f, &mut self.u, eps);
                    self.rebuild(f, eps);
                }
            }
            result.iterations += it;
            if last {
                result.converged = hit;
                if !hit {
                    let statistics = self.plan_stats(f, eps);
                    result.converged = statistics.1 <= opts.tol;
                    result.statistics = Some(statistics);
                }
            }
        }
        result
    }
}

/// Log-domain view of a problem: log-weights and the cost matrix. Used by
/// the Sinkhorn–Knopp method and as the fallback of the kernel iterations (also by
/// [`crate::unbalanced`]).
pub(crate) struct LogState<'a> {
    pub(crate) a: &'a [f64],
    pub(crate) b: &'a [f64],
    log_a: OnceCell<Vec<f64>>,
    log_b: OnceCell<Vec<f64>>,
    pub(crate) cost: &'a [f64],
    n: usize,
    m: usize,
}

impl<'a> LogState<'a> {
    pub(crate) fn new(a: &'a [f64], b: &'a [f64], cost: &'a [f64]) -> Self {
        Self {
            a,
            b,
            log_a: OnceCell::new(),
            log_b: OnceCell::new(),
            cost,
            n: a.len(),
            m: b.len(),
        }
    }

    // Kernel scaling uses the original weights. Allocate and compute their logs
    // only if a log-domain fallback (or a dense result check) actually needs them.
    fn log_a(&self) -> &[f64] {
        self.log_a
            .get_or_init(|| memory_phase::capacity_collect!(self.a.iter().map(|&x| safe_ln(x))))
    }

    fn log_b(&self) -> &[f64] {
        self.log_b
            .get_or_init(|| memory_phase::capacity_collect!(self.b.iter().map(|&x| safe_ln(x))))
    }

    /// `out_i = −ε LSE_j[ log b_j + (g_j − C_ij)/ε ]`; `w`, `buf` scratch (m).
    fn update_f(&self, g: &[f64], eps: f64, out: &mut [f64], w: &mut [f64], buf: &mut [f64]) {
        let m = self.m;
        let inv = 1.0 / eps;
        for ((x, &lb), &gj) in w.iter_mut().zip(self.log_b()).zip(g) {
            *x = lb + gj * inv;
        }
        let ek = ExpK::new();
        let buf = &mut buf[..m];
        for (i, o) in out.iter_mut().enumerate() {
            let row = &self.cost[i * m..(i + 1) * m];
            let mx = fastmath::affine_max(buf, w, row, inv);
            // `check_weights` guarantees some b_j > 0, so mx is finite.
            for x in buf.iter_mut() {
                *x = ek.exp(*x - mx);
            }
            *o = -eps * (mx + fastmath::sum(buf).ln());
        }
    }

    pub(crate) fn update_f_alloc(&self, g: &[f64], eps: f64) -> Vec<f64> {
        let (mut out, mut w, mut buf) = (
            memory_phase::capacity_repeat!(0.0, self.n, (self.n) as u64),
            memory_phase::capacity_repeat!(0.0, self.m, (self.m) as u64),
            memory_phase::capacity_repeat!(0.0, self.m, (self.m) as u64),
        );
        self.update_f(g, eps, &mut out, &mut w, &mut buf);
        out
    }

    /// `out_j = −ε LSE_i[ log a_i + (f_i − C_ij)/ε ]` — column sweep, done as
    /// a running max/sum over rows so the cost matrix is read row-major.
    fn update_g(&self, f: &[f64], eps: f64, out: &mut [f64], mx: &mut [f64], sm: &mut [f64]) {
        let m = self.m;
        let inv = 1.0 / eps;
        let (mx, sm) = (&mut mx[..m], &mut sm[..m]);
        let log_a = self.log_a();
        for x in mx.iter_mut() {
            *x = f64::NEG_INFINITY;
        }
        for i in 0..self.n {
            let row = &self.cost[i * m..(i + 1) * m];
            let fi = log_a[i] + f[i] * inv;
            for (x, &c) in mx.iter_mut().zip(row) {
                let v = fi - c * inv;
                *x = if v > *x { v } else { *x };
            }
        }
        for x in sm.iter_mut() {
            *x = 0.0;
        }
        let ek = ExpK::new();
        for i in 0..self.n {
            let row = &self.cost[i * m..(i + 1) * m];
            let fi = log_a[i] + f[i] * inv;
            for ((s, &c), &x) in sm.iter_mut().zip(row).zip(mx.iter()) {
                *s += ek.exp(fi - c * inv - x);
            }
        }
        // `check_weights` guarantees at least one a_i > 0, so every mx[j] is finite.
        for j in 0..m {
            out[j] = -eps * (mx[j] + sm[j].ln());
        }
    }

    pub(crate) fn update_g_alloc(&self, f: &[f64], eps: f64) -> Vec<f64> {
        let (mut out, mut mx, mut sm) = (
            memory_phase::capacity_repeat!(0.0, self.m, (self.m) as u64),
            memory_phase::capacity_repeat!(0.0, self.m, (self.m) as u64),
            memory_phase::capacity_repeat!(0.0, self.m, (self.m) as u64),
        );
        self.update_g(f, eps, &mut out, &mut mx, &mut sm);
        out
    }

    /// `f ← T_f(g)` in place, then returns `T_g(f)` (one log-domain sweep).
    fn log_sweep(&self, f: &mut [f64], g: &[f64], eps: f64) -> Vec<f64> {
        let fnew = self.update_f_alloc(g, eps);
        f.copy_from_slice(&fnew);
        self.update_g_alloc(f, eps)
    }

    /// The ε schedule with dense sweeps, falling back to log-domain sweeps
    /// on a level whose kernel underflows.
    fn run_dense(
        &self,
        f: &mut [f64],
        g: &mut [f64],
        schedule: &[f64],
        opts: &SinkhornOptions,
    ) -> (usize, bool) {
        let n_levels = schedule.len();
        let mut total = 0;
        let mut converged = false;
        for (li, &eps) in schedule.iter().enumerate() {
            let last = li + 1 == n_levels;
            let budget = if last {
                opts.max_iter
            } else {
                opts.max_iter.min(LEVEL_BUDGET)
            };
            let (it, hit) = match self.iterate_dense(f, g, eps, budget, opts, last) {
                Some(r) => r,
                None => self.iterate_log(f, g, eps, budget, opts, last),
            };
            total += it;
            if last {
                converged = hit;
            }
        }
        (total, converged)
    }

    fn iterate_log(
        &self,
        f: &mut [f64],
        g: &mut [f64],
        eps: f64,
        budget: usize,
        opts: &SinkhornOptions,
        to_tolerance: bool,
    ) -> (usize, bool) {
        let (n, m) = (self.n, self.m);
        let mut w = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
        let mut buf = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
        let mut mx = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
        let mut sm = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
        let mut fnew = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
        let mut gnew = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
        let mut iters = 0;
        let mut hit = false;
        for it in 0..budget {
            self.update_f(g, eps, &mut fnew, &mut w, &mut buf);
            f.copy_from_slice(&fnew);
            self.update_g(f, eps, &mut gnew, &mut mx, &mut sm);
            let mut delta = 0.0_f64;
            for j in 0..m {
                delta = delta.max((gnew[j] - g[j]).abs());
            }
            g.copy_from_slice(&gnew);
            iters += 1;
            if to_tolerance {
                if it % opts.check_every == 0 {
                    // The updated columns are exact only in real arithmetic.
                    if self.row_marginal_error(f, g, eps) <= opts.tol
                        && self.cost_and_marginal_error(f, g, eps).1 <= opts.tol
                    {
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
            hit = self.cost_and_marginal_error(f, g, eps).1 <= opts.tol;
        }
        (iters, hit)
    }

    /// Multiplicative Sinkhorn on `K = exp(−C/ε)`. Returns `None` if K
    /// underflows (a zero row/column sum), so the caller can fall back to log.
    ///
    /// At the target level (`to_tolerance`) the updates are over-relaxed as
    /// in [`Scaling::run`] when `opts.overrelaxation` is set, and every sweep
    /// is screened with the marginal error of its incoming iterate: the row
    /// error falls out of the `u` update and the column error out of the
    /// previous `v` update, so the screen costs no extra mat-vec.
    fn iterate_dense(
        &self,
        f: &mut [f64],
        g: &mut [f64],
        eps: f64,
        budget: usize,
        opts: &SinkhornOptions,
        to_tolerance: bool,
    ) -> Option<(usize, bool)> {
        let (n, m) = (self.n, self.m);
        let inv = 1.0 / eps;
        let ek = ExpK::new();
        let k: Vec<f64> =
            memory_phase::capacity_collect!(self.cost.iter().map(|&c| ek.exp(-c * inv)));
        // Warm start: u = exp(f/ε), v = exp(g/ε) (with the a⊗b reference measure).
        let mut u: Vec<f64> = memory_phase::capacity_collect!(f.iter().map(|&x| (x * inv).exp()));
        let mut v: Vec<f64> = memory_phase::capacity_collect!(g.iter().map(|&x| (x * inv).exp()));
        let mut unew = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
        let mut bv = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
        let mut ktu = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
        // Over-relaxation at the target level only; coarse levels are warm starts.
        let mut relax = (to_tolerance && opts.overrelaxation).then(Relax::new);
        // Column error of (u, v): unknown before the first `v` update.
        let mut col_err = f64::INFINITY;
        let mut iters = 0;
        let mut hit = false;
        for it in 0..budget {
            let omega = relax.as_ref().map_or(1.0, Relax::omega);
            // kv_i = Σ_j K_ij b_j v_j ; u_i ← 1 / kv_i   (P_ij = a_i u_i K_ij b_j v_j)
            for ((x, &bj), &vj) in bv.iter_mut().zip(self.b).zip(&v) {
                *x = bj * vj;
            }
            let mut row_err = 0.0;
            for i in 0..n {
                let kv = fastmath::dot(&k[i * m..(i + 1) * m], &bv);
                if self.a[i] > 0.0 {
                    if !(kv > 0.0 && kv.is_finite()) {
                        return None;
                    }
                    row_err += self.a[i] * (u[i] * kv - 1.0).abs();
                }
                unew[i] = if kv > 0.0 {
                    relax::step(u[i], kv, omega, &ek)
                } else {
                    0.0
                };
            }
            if to_tolerance {
                let err = row_err + col_err;
                // The screen is exact only in real arithmetic: certify (u, v)
                // against the reported residual before stopping on it.
                if it > 0 && err <= opts.tol {
                    dense_potentials(f, g, &u, &v, eps);
                    if self.cost_and_marginal_error(f, g, eps).1 <= opts.tol {
                        hit = true;
                        break;
                    }
                }
                if let Some(r) = relax.as_mut() {
                    r.observe(err);
                }
            }
            u.copy_from_slice(&unew);
            for x in ktu.iter_mut() {
                *x = 0.0;
            }
            for i in 0..n {
                let row = &k[i * m..(i + 1) * m];
                let au = self.a[i] * u[i];
                for (t, &kj) in ktu.iter_mut().zip(row) {
                    *t += kj * au;
                }
            }
            let mut delta = 0.0_f64;
            col_err = 0.0;
            for j in 0..m {
                let t = ktu[j];
                if self.b[j] > 0.0 && !(t > 0.0 && t.is_finite()) {
                    return None;
                }
                let nv = if t > 0.0 {
                    relax::step(v[j], t, omega, &ek)
                } else {
                    0.0
                };
                if self.b[j] > 0.0 {
                    col_err += self.b[j] * (nv * t - 1.0).abs();
                }
                delta = delta.max((nv - v[j]).abs() / nv.abs().max(1e-300));
                v[j] = nv;
            }
            iters += 1;
            if !to_tolerance && delta < 1e-9 {
                break;
            }
        }
        dense_potentials(f, g, &u, &v, eps);
        if to_tolerance && !hit {
            hit = self.cost_and_marginal_error(f, g, eps).1 <= opts.tol;
        }
        Some((iters, hit))
    }

    /// `Σ_i |a_i Σ_j b_j exp((f_i + g_j − C_ij)/ε) − a_i|` (log domain).
    fn row_marginal_error(&self, f: &[f64], g: &[f64], eps: f64) -> f64 {
        let m = self.m;
        let inv = 1.0 / eps;
        let log_b = self.log_b();
        let w: Vec<f64> = memory_phase::capacity_collect!((0..m).map(|j| log_b[j] + g[j] * inv));
        let mut buf = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
        let ek = ExpK::new();
        let mut err = 0.0;
        for i in 0..self.n {
            let row = &self.cost[i * m..(i + 1) * m];
            let fi = f[i] * inv;
            for ((x, &ww), &c) in buf.iter_mut().zip(&w).zip(row) {
                *x = ek.exp(fi + ww - c * inv);
            }
            let s = fastmath::sum(&buf);
            err += (self.a[i] * s - self.a[i]).abs();
        }
        err
    }

    /// Statistics in exactly the arithmetic of `plan_from_potentials`.
    /// Sequential row/column sums define the reported floating-point residual.
    fn potential_statistics(
        &self,
        f: impl Iterator<Item = f64>,
        g: &[f64],
        eps: f64,
        col: &mut [f64],
    ) -> PlanStatistics {
        col.fill(0.0);
        let inv = 1.0 / eps;
        let ek = ExpK::new();
        let mut tc = 0.0;
        let mut err = 0.0;
        // Compensate the plan mass separately. The public marginal sums
        // keep their sequential arithmetic and the solve needs no dense plan.
        let mut mass = 0.0;
        let mut correction = 0.0;
        for ((row, &ai), fi) in self.cost.chunks_exact(self.m).zip(self.a).zip(f) {
            let mut row_sum = 0.0;
            for (((&c, &bj), &gj), cj) in row.iter().zip(self.b).zip(g).zip(col.iter_mut()) {
                let p = weighted_exp(ai * bj, (fi + gj - c) * inv, &ek);
                let adjusted = p - correction;
                let next = mass + adjusted;
                correction = (next - mass) - adjusted;
                mass = next;
                row_sum += p;
                *cj += p;
                tc += p * c;
            }
            err += (row_sum - ai).abs();
        }
        for (&cj, &bj) in col.iter().zip(self.b) {
            err += (cj - bj).abs();
        }
        (tc, err, mass)
    }

    /// Public-plan cost and residual without allocating the dense plan.
    fn cost_and_marginal_error(&self, f: &[f64], g: &[f64], eps: f64) -> PlanStatistics {
        let mut col = memory_phase::capacity_repeat!(0.0, self.m, (self.m) as u64);
        self.potential_statistics(f.iter().copied(), g, eps, &mut col)
    }
}

/// Preview `kernel::absorb` without changing the solver state.
fn absorbed_potential(potential: f64, scale: f64, eps: f64) -> f64 {
    if scale == 1.0 {
        potential
    } else {
        potential + eps * scale.ln()
    }
}

/// The potentials exported by the Sinkhorn–Knopp method, also used for the stopping criterion.
fn dense_potentials(f: &mut [f64], g: &mut [f64], u: &[f64], v: &[f64], eps: f64) {
    for (out, &scale) in f.iter_mut().zip(u).chain(g.iter_mut().zip(v)) {
        *out = if scale > 0.0 { eps * scale.ln() } else { 0.0 };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divergence_source_identifies_the_unbalanced_cross_solve() {
        use std::error::Error;
        let err = sinkhorn_divergence_detailed(
            &[1.],
            &[2.],
            &[0.],
            &[0.],
            &[0.],
            &SinkhornOptions::default(),
        )
        .unwrap_err();
        assert_eq!(err.term, DivergenceTerm::Xy);
        assert_eq!(
            err.source().unwrap().downcast_ref::<OtError>(),
            Some(&OtError::MassMismatch {
                sum_a: 1.,
                sum_b: 2.
            })
        );
    }

    #[test]
    fn a_plan_of_mismatched_lengths_is_an_error_not_a_truncated_plan() {
        let shape = |expected, got, what| {
            Err(OtError::Shape {
                expected,
                got,
                what,
            })
        };
        // the cost has one entry for a 1 × 2 plan
        assert_eq!(
            plan_from_potentials(&[1.0], &[0.5, 0.5], &[0.0], &[0.0], &[0.0, 0.0], 1.0),
            shape(2, 1, "cost")
        );
        // f shorter than a, g longer than b
        assert_eq!(
            plan_from_potentials(&[0.5, 0.5], &[1.0], &[0.0, 1.0], &[0.0], &[0.0], 1.0),
            shape(2, 1, "f")
        );
        assert_eq!(
            plan_from_potentials(&[1.0], &[1.0], &[0.0], &[0.0], &[0.0, 0.0], 1.0),
            shape(1, 2, "g")
        );
        let r = sinkhorn(
            &[0.5, 0.5],
            &[0.5, 0.5],
            &[0.0, 1.0, 1.0, 0.0],
            &SinkhornOptions {
                reg: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            r.plan(&[0.5, 0.5], &[1.0], &[0.0, 1.0], 0.5),
            shape(1, 2, "g")
        );
        assert_eq!(
            r.plan(&[0.5, 0.5], &[0.5, 0.5], &[0.0, 1.0, 1.0], 0.5),
            shape(4, 3, "cost")
        );
        assert_eq!(
            r.plan(&[0.5, 0.5], &[0.5, 0.5], &[0.0, 1.0, 1.0, 0.0], 0.5)
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn certified_final_statistics_are_not_recomputed_for_reporting() {
        for &(a, b, cost) in &[
            (&[0.3, 0.7][..], &[0.6, 0.4][..], &[0.0, 0.2, 0.8, 0.1][..]),
            (&[0.5, 0.5][..], &[0.5, 0.5][..], &[0.0, 0.4, 0.4, 0.0][..]),
        ] {
            for max_iter in [0, 1, 2000] {
                PLAN_STATS_EVALUATIONS.with(|count| count.set(0));
                let r = sinkhorn(
                    a,
                    b,
                    cost,
                    &SinkhornOptions {
                        reg: 0.2,
                        tol: 1e-9,
                        max_iter,
                        epsilon_scaling: None,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(
                    PLAN_STATS_EVALUATIONS.with(|count| count.get()),
                    1,
                    "final certification must also supply the report: {r:?}"
                );
                assert!(r.transport_cost.is_finite() && r.marginal_error.is_finite());
            }
        }
    }

    #[test]
    fn returned_statistics_match_the_final_state_after_continuation_and_reuse() {
        let a = [0.3, 0.7];
        let b = [0.6, 0.4];
        for cost in [[0.0, 0.2, 0.8, 0.1], [5000.0, 5000.0, 0.0, 1.0]] {
            let state = LogState::new(&a, &b, &cost);
            let mut scaling = Scaling::new(&state);
            let (mut f, mut g) = ([0.0; 2], [0.0; 2]);
            for max_iter in [0, 1, 2000] {
                for tol in [0.0, 1e-16, 1e-9] {
                    let opts = SinkhornOptions {
                        reg: 0.2,
                        max_iter,
                        tol,
                        ..Default::default()
                    };
                    let result = scaling.run(&mut f, &mut g, &[0.8, 0.4, 0.2], &opts, None, None);
                    assert_eq!(
                        result.statistics,
                        Some(scaling.plan_stats(&f, &g, opts.reg))
                    );
                    assert_eq!(result.converged, result.statistics.unwrap().1 <= tol);
                }
            }
        }
        let cost = [0.0, 0.4, 0.4, 0.0];
        let state = LogState::new(&a, &a, &cost);
        let mut scaling = SymScaling::new(&state);
        let mut f = [0.0; 2];
        for max_iter in [0, 1, 2000] {
            for tol in [0.0, 1e-16, 1e-9] {
                let opts = SinkhornOptions {
                    reg: 0.2,
                    max_iter,
                    tol,
                    ..Default::default()
                };
                let result = scaling.run(&mut f, &[0.8, 0.4, 0.2], &opts);
                assert_eq!(result.statistics, Some(scaling.plan_stats(&f, opts.reg)));
                assert_eq!(result.converged, result.statistics.unwrap().1 <= tol);
            }
        }
    }

    #[test]
    fn convergence_is_certified_by_the_reported_full_marginal_error() {
        type Problem<'a> = (&'a [f64], &'a [f64], &'a [f64], f64);
        let problems: &[Problem<'_>] = &[
            (&[0.3, 0.7], &[0.6, 0.4], &[0.0, 0.2, 0.8, 0.1], 0.05),
            // The internal symmetric screen can pass below the rounding floor
            // of the exported potentials. Exercise failed certification in the
            // unit instance too, and require continuation to the full budget.
            (
                &[0.3, 0.7],
                &[0.3, 0.7],
                &[1000.0, 1000.4, 1000.4, 1000.1],
                0.2,
            ),
            (
                &[0.1, 0.2, 0.7],
                &[0.1, 0.2, 0.7],
                &[0.0, 0.4, 0.8, 0.4, 0.0, 0.3, 0.8, 0.3, 0.0],
                0.2,
            ),
            (&[0.5, 0.5], &[0.3, 0.7], &[5000.0, 5000.0, 0.0, 1.0], 1.0),
            (&[0.5, 0.5], &[0.25, 0.75], &[0.0; 4], 1.0),
            // Vanishing rows/columns with zero target mass stay in the dense
            // path and export finite potentials for their zero scalings.
            (
                &[0.0, 1.0],
                &[0.0, 1.0],
                &[5000.0, 5001.0, 5000.0, 0.0],
                1.0,
            ),
            (
                &[0.0, 0.3, 0.7],
                &[0.6, 0.4],
                &[0.7, 0.2, 0.0, 0.2, 0.8, 0.1],
                0.05,
            ),
        ];
        for (case, &(a, b, cost, reg)) in problems.iter().enumerate() {
            for method in [Method::SinkhornStabilized, Method::SinkhornKnopp] {
                for overrelaxation in [false, true] {
                    for epsilon_scaling in [None, Some(0.5)] {
                        for tol in [0.0, f64::EPSILON / 4.0, f64::EPSILON, 1e-15, 1e-12, 1e-6] {
                            for max_iter in [0, 1, 1000] {
                                let opts = SinkhornOptions {
                                    reg,
                                    tol,
                                    max_iter,
                                    method,
                                    epsilon_scaling,
                                    overrelaxation,
                                    ..Default::default()
                                };
                                let r = sinkhorn(a, b, cost, &opts).unwrap();
                                let certified =
                                    r.marginal_error.is_finite() && r.marginal_error <= tol;
                                assert_eq!(r.converged, certified, "case {case} {opts:?}: {r:?}");
                                assert!(
                                    r.converged
                                        || epsilon_scaling.is_some()
                                        || r.iterations == max_iter,
                                    "premature stop: case {case} {opts:?}: {r:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn warm_plan_status_certifies_the_materialized_marginals() {
        let (a, b) = ([0.5, 0.5], [0.25, 0.75]);
        for cost in [[0.0; 4], [0.0, 0.2, 0.8, 0.1]] {
            for tol in [0.0, 1e-16, 1e-9] {
                for max_iter in [0, 1, 1000] {
                    let opts = SinkhornOptions {
                        reg: 0.05,
                        tol,
                        max_iter,
                        epsilon_scaling: None,
                        ..Default::default()
                    };
                    let (mut f, mut g, mut plan) = ([0.0; 2], [0.0; 2], [0.0; 4]);
                    let (iterations, converged) =
                        scaling_plan_warm(&a, &b, &cost, &opts, &mut f, &mut g, &mut plan);
                    let residual = (plan[0] + plan[1] - a[0]).abs()
                        + (plan[2] + plan[3] - a[1]).abs()
                        + (plan[0] + plan[2] - b[0]).abs()
                        + (plan[1] + plan[3] - b[1]).abs();
                    assert!(converged || iterations == max_iter,
                        "premature warm stop: {opts:?}, iterations={iterations}, residual={residual}");
                    assert_eq!(
                        converged,
                        residual <= tol,
                        "{opts:?}, residual={residual}, plan={plan:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn warm_plan_failed_certification_continues_to_the_budget() {
        for n in [2, 3, 8] {
            for m in [2, 3, 5] {
                let a = vec![1.0 / n as f64; n];
                let b = vec![1.0 / m as f64; m];
                let cost: Vec<f64> = (0..n * m)
                    .map(|i| ((i * 37 + 17) % 101) as f64 / 41.0)
                    .collect();
                for tol in [0.0, 1e-16, 1e-9] {
                    let opts = SinkhornOptions {
                        reg: 0.2,
                        tol,
                        max_iter: 1000,
                        epsilon_scaling: None,
                        ..Default::default()
                    };
                    let (mut f, mut g, mut plan) = (vec![0.0; n], vec![0.0; m], vec![0.0; n * m]);
                    let (it, converged) =
                        scaling_plan_warm(&a, &b, &cost, &opts, &mut f, &mut g, &mut plan);
                    assert!(
                        converged || it == opts.max_iter,
                        "n={n} m={m} tol={tol} it={it}"
                    );
                }
            }
        }
    }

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
        let p = r.plan(&a, &a, &c, 0.5).unwrap();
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
                method: Method::SinkhornKnopp,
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
    fn kernel_and_log_domain_iterations_reach_the_same_fixed_point() {
        // The log-domain iteration (the fallback) run to tolerance on its own
        // must agree with the default kernel path.
        let a = [0.1, 0.4, 0.2, 0.3, 0.0];
        let b = [0.25, 0.25, 0.3, 0.2];
        let c: Vec<f64> = (0..20).map(|e| ((e * 7) % 5) as f64 * 0.3).collect();
        let opts = SinkhornOptions {
            reg: 0.05,
            tol: 1e-13,
            ..Default::default()
        };
        let r = sinkhorn(&a, &b, &c, &opts).unwrap();
        let st = LogState::new(&a, &b, &c);
        let (mut f, mut g) = (vec![0.0; 5], vec![0.0; 4]);
        let sched = kernel::schedule(&c, opts.reg, opts.epsilon_scaling).unwrap();
        for (li, &eps) in sched.iter().enumerate() {
            let last = li + 1 == sched.len();
            let (_, hit) = st.iterate_log(&mut f, &mut g, eps, 10_000, &opts, last);
            assert!(hit || !last);
        }
        let (tc, err, _) = st.cost_and_marginal_error(&f, &g, opts.reg);
        assert!(err < 1e-12, "log path err {err}");
        // a budget that ends between checks is judged on the final iterate
        let tight = SinkhornOptions {
            tol: 1e-300,
            check_every: 5,
            ..opts.clone()
        };
        assert_eq!(
            st.iterate_log(&mut f, &mut g, opts.reg, 3, &tight, true),
            (3, false)
        );
        assert!(
            (tc - r.transport_cost).abs() < 1e-12,
            "{tc} vs {}",
            r.transport_cost
        );
        assert!(r.marginal_error < 1e-12);
    }

    #[test]
    fn dense_column_underflow_requests_fallback_and_preserves_the_certificate() {
        // Every row has a finite kernel entry, but the second column vanishes.
        // The dense row updates succeed; its column update must request the
        // log fallback rather than divide by zero or claim convergence.
        let a = [0.5, 0.5];
        let cost = [0.0, 5000.0, 1.0, 5000.0];
        let opts = SinkhornOptions {
            reg: 1.0,
            method: Method::SinkhornKnopp,
            epsilon_scaling: None,
            tol: 1e-12,
            ..Default::default()
        };
        let state = LogState::new(&a, &a, &cost);
        let (mut f, mut g) = ([0.0; 2], [0.0; 2]);
        assert_eq!(
            state.iterate_dense(&mut f, &mut g, opts.reg, 1, &opts, true),
            None
        );
        let result = sinkhorn(&a, &a, &cost, &opts).unwrap();
        assert!(result.converged && result.marginal_error <= opts.tol);
        assert!(result.f.iter().chain(&result.g).all(|x| x.is_finite()));
        let (_, independently_evaluated_error, _) =
            state.cost_and_marginal_error(&result.f, &result.g, opts.reg);
        assert_eq!(result.marginal_error, independently_evaluated_error);
    }

    #[test]
    fn vanishing_kernel_rows_and_columns_take_log_domain_sweeps() {
        // No ε-scaling, f = g = 0: row 0 of exp(−C/ε) underflows to zero.
        let a = [0.5, 0.5];
        let opts = SinkhornOptions {
            reg: 1.0,
            epsilon_scaling: None,
            tol: 1e-12,
            ..Default::default()
        };
        let rows = sinkhorn(&a, &a, &[5000.0, 5000.0, 0.0, 1.0], &opts).unwrap();
        assert!(rows.converged && rows.marginal_error < 1e-10);
        // column 1 unreachable while every row stays finite
        let cols = sinkhorn(&a, &a, &[0.0, 5000.0, 1.0, 5000.0], &opts).unwrap();
        assert!(cols.converged && cols.marginal_error < 1e-10);
        // scalings beyond τ are absorbed: K̂ row 0 ≈ e^-100, u_0 ≈ 1e43
        let big = sinkhorn(&a, &[0.3, 0.7], &[100.0, 101.0, 0.0, 1.0], &opts).unwrap();
        assert!(big.converged);
        let f0 = big.f[0];
        assert!(f0 > 90.0, "f0 = {f0}");
        // symmetric problem with a vanishing row (diagonal cost 5000)
        let sym = symmetric_sinkhorn(&a, &[5000.0, 5000.0, 5000.0, 0.0], &opts).unwrap();
        assert!(sym.converged && sym.marginal_error < 1e-10);
        // symmetric scalings beyond τ
        let symbig = symmetric_sinkhorn(&a, &[200.0, 201.0, 201.0, 0.0], &opts).unwrap();
        assert!(symbig.converged && symbig.marginal_error < 1e-10);
        // symmetric budget exhausted: the final iterate is checked
        let sym1 = symmetric_sinkhorn(
            &[0.3, 0.7],
            &[0.0, 3.0, 3.0, 0.0],
            &SinkhornOptions {
                max_iter: 2,
                tol: 1e-300,
                ..opts.clone()
            },
        )
        .unwrap();
        assert!(!sym1.converged && sym1.iterations == 2);
        // budget exhausted right after a vanishing-row sweep: flag
        let short = sinkhorn(
            &a,
            &a,
            &[5000.0, 5000.0, 0.0, 1.0],
            &SinkhornOptions {
                max_iter: 1,
                ..opts.clone()
            },
        )
        .unwrap();
        assert_eq!(short.iterations, 1);
    }

    /// Two non-uniform histograms on a line, shifted and squeezed (n = 64).
    fn line_problem() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = 64;
        let x = |i: usize| i as f64 / (n - 1) as f64;
        let mut a: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64 * 0.3).sin().abs()).collect();
        let mut b: Vec<f64> = (0..n)
            .map(|j| 1.0 + (j as f64 * 0.17).cos().abs())
            .collect();
        let (sa, sb): (f64, f64) = (a.iter().sum(), b.iter().sum());
        a.iter_mut().for_each(|v| *v /= sa);
        b.iter_mut().for_each(|v| *v /= sb);
        let c = (0..n * n)
            .map(|e| (x(e / n) - 0.8 * x(e % n) - 0.1).powi(2))
            .collect();
        (a, b, c)
    }

    #[test]
    fn overrelaxation_reaches_the_same_fixed_point_in_fewer_sweeps() {
        let (a, b, c) = line_problem();
        // spread/ε ≈ 200 (single level when relaxed) and ≈ 2000 (ε-scaling kept)
        for reg in [4e-3, 4e-4] {
            let plain = SinkhornOptions {
                reg,
                tol: 1e-11,
                max_iter: 100_000,
                overrelaxation: false,
                ..Default::default()
            };
            let relaxed = SinkhornOptions {
                overrelaxation: true,
                ..plain.clone()
            };
            let r0 = sinkhorn(&a, &b, &c, &plain).unwrap();
            let r1 = sinkhorn(&a, &b, &c, &relaxed).unwrap();
            assert!(r0.converged && r1.converged);
            assert!(r1.marginal_error <= 1e-11, "{}", r1.marginal_error);
            assert!(
                r1.iterations * 3 < r0.iterations * 2,
                "ε {reg}: {} relaxed vs {} plain sweeps",
                r1.iterations,
                r0.iterations
            );
            let (p0, p1) = (
                r0.plan(&a, &b, &c, reg).unwrap(),
                r1.plan(&a, &b, &c, reg).unwrap(),
            );
            let dp = p0
                .iter()
                .zip(&p1)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(dp < 1e-11, "ε {reg}: plan diff {dp}");
            assert!((r0.transport_cost - r1.transport_cost).abs() < 1e-12);
            // relaxed solves skip the ε-scaling warm starts for a small spread/ε
            let r2 = sinkhorn(
                &a,
                &b,
                &c,
                &SinkhornOptions {
                    epsilon_scaling: None,
                    ..relaxed.clone()
                },
            )
            .unwrap();
            assert_eq!(r1.f == r2.f, reg == 4e-3, "ε {reg}");
        }
    }

    /// The ot-site quick start: x = {(0,0), (1,0), (0,1)}, y = x + (2,2) with
    /// the last two points swapped, uniform weights, squared distances. Its
    /// entropic plan is close to a permutation, so plain sweeps contract at
    /// `λ = 1 − 9.1e-5` (second singular value squared of
    /// `diag(a)^{-½} P diag(b)^{-½}`) at ε = 0.1, about 11 000 sweeps per
    /// e-fold of the error; plain dense sweeps stopped at 1.9e-7 after the
    /// default 10 000.
    #[test]
    fn quick_start_problem_converges_with_both_methods() {
        let c = [8.0, 13.0, 13.0, 5.0, 8.0, 10.0, 5.0, 10.0, 8.0];
        let w = [1.0 / 3.0; 3];
        // ⟨P_ε, C⟩ from Newton's method on the marginal equations at 50
        // digits (mpmath); POT 0.9.6 `sinkhorn2(method="sinkhorn_log")`
        // agrees to 4e-16 relative.
        for (reg, reference) in [(0.1, 8.000_060_531_865_659), (0.05, 8.000_000_002_748_205)] {
            for method in [Method::SinkhornStabilized, Method::SinkhornKnopp] {
                let opts = SinkhornOptions {
                    reg,
                    method,
                    ..Default::default()
                };
                let r = sinkhorn(&w, &w, &c, &opts).unwrap();
                assert!(
                    r.converged && r.iterations < opts.max_iter,
                    "ε {reg} {method:?}: error {} after {} sweeps",
                    r.marginal_error,
                    r.iterations
                );
                let rel = (r.transport_cost - reference).abs() / reference;
                assert!(
                    rel <= 1e-6,
                    "ε {reg} {method:?}: cost {} ({rel:e})",
                    r.transport_cost
                );
            }
        }
    }

    #[test]
    fn a_stalled_cold_start_restarts_on_the_epsilon_schedule() {
        // The README's three points: x = (0,0), (1,0), (0,1), y = (1,1),
        // (2,0), (0,2), squared distances. The plan is close to a
        // permutation; from zero at ε ≤ 0.05 the relaxed sweeps enter a 1/t
        // phase (10,000 sweeps left the marginal error at 4.4e-5), while the
        // ε schedule converges in about 30 sweeps.
        let a = [1.0 / 3.0; 3];
        let c = [2.0, 4.0, 4.0, 1.0, 1.0, 5.0, 1.0, 5.0, 1.0];
        for reg in [0.05, 0.02, 0.01] {
            let opts = SinkhornOptions {
                reg,
                ..Default::default()
            };
            let r = sinkhorn(&a, &a, &c, &opts).unwrap();
            assert!(
                r.converged,
                "ε {reg}: {} after {}",
                r.marginal_error, r.iterations
            );
            assert!(
                (r.transport_cost - 4.0 / 3.0).abs() < 1e-6,
                "ε {reg}: {}",
                r.transport_cost
            );
            // three windows of the progress test, then the schedule
            assert!(
                r.iterations <= 3 * kernel::PROGRESS_WINDOW + 40,
                "ε {reg}: {}",
                r.iterations
            );
            // the restart is the scheduled solve from zero, sweep for sweep
            let (_, full) = kernel::schedule_for(&c, reg, opts.epsilon_scaling, true).unwrap();
            let state = LogState::new(&a, &a, &c);
            let mut s = Scaling::new(&state);
            let (mut f, mut g) = (vec![0.0; 3], vec![0.0; 3]);
            let scheduled = s.run(&mut f, &mut g, &full.unwrap(), &opts, None, None);
            s.absorb(&mut f, &mut g, reg);
            assert_eq!((r.f, r.g), (f, g), "ε {reg}");
            assert_eq!(
                r.iterations,
                3 * kernel::PROGRESS_WINDOW + scheduled.iterations
            );
            // the remaining budget is respected
            let short = SinkhornOptions {
                max_iter: 3 * kernel::PROGRESS_WINDOW + 5,
                ..opts.clone()
            };
            let r = sinkhorn(&a, &a, &c, &short).unwrap();
            assert!(
                r.iterations <= short.max_iter + full_coarse_sweeps(&c, reg),
                "ε {reg}: {}",
                r.iterations
            );
        }
        // without ε-scaling there is nothing to fall back to: the stall is reported
        let r = sinkhorn(
            &a,
            &a,
            &c,
            &SinkhornOptions {
                reg: 0.05,
                epsilon_scaling: None,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!r.converged && r.iterations == 10_000);
    }

    /// At most `LEVEL_BUDGET` sweeps per coarse level of the schedule.
    fn full_coarse_sweeps(c: &[f64], reg: f64) -> usize {
        (kernel::schedule(c, reg, Some(0.5)).unwrap().len() - 1) * LEVEL_BUDGET
    }

    #[test]
    fn plans_are_invariant_under_a_constant_cost_shift() {
        // P(C + c) = P(C) in real arithmetic. Exported f64 potentials lose
        // precision at large offsets, so test plan agreement and status.
        let a = [0.05, 0.2, 0.3, 0.1, 0.15, 0.2];
        let b = [0.3, 0.1, 0.2, 0.25, 0.15];
        let c: Vec<f64> = (0..30).map(|e| ((e * 13) % 7) as f64 * 0.21).collect();
        let opts = SinkhornOptions {
            reg: 0.05,
            tol: 1e-12,
            ..Default::default()
        };
        let r0 = sinkhorn(&a, &b, &c, &opts).unwrap();
        let p0 = r0.plan(&a, &b, &c, opts.reg).unwrap();
        for shift in [1e3, -1e3, 1e6] {
            let cs: Vec<f64> = c.iter().map(|&x| x + shift).collect();
            for es in [Some(0.5), None] {
                let o = SinkhornOptions {
                    epsilon_scaling: es,
                    ..opts.clone()
                };
                let r = sinkhorn(&a, &b, &cs, &o).unwrap();
                let p = r.plan(&a, &b, &cs, opts.reg).unwrap();
                let mut residual = 0.0;
                for (i, &ai) in a.iter().enumerate() {
                    residual += (p[i * b.len()..(i + 1) * b.len()].iter().sum::<f64>() - ai).abs();
                }
                for (j, &bj) in b.iter().enumerate() {
                    residual += ((0..a.len()).map(|i| p[i * b.len() + j]).sum::<f64>() - bj).abs();
                }
                assert_eq!(r.marginal_error, residual);
                assert_eq!(r.converged, residual <= opts.tol, "shift {shift} {es:?}");
                let dp = p
                    .iter()
                    .zip(&p0)
                    .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
                assert!(
                    dp < 1e-9 * shift.abs().max(1.0) / 1e3,
                    "shift {shift} {es:?}: plan diff {dp}"
                );
                assert!((r.transport_cost - shift - r0.transport_cost).abs() < 1e-9 * shift.abs());
            }
        }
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
        // Perturb b slightly: no longer symmetric, alternating scheme, flag.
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
    fn zero_weight_point_with_an_overflowing_kernel_entry_gives_finite_results() {
        // Point 1 has no mass and lies far from the weighted
        // points, so f_1 ≈ 0.81 and K̂_11 = exp(2 f_1 / ε) overflows at
        // ε = 1e-3. It only ever multiplies a_1 = 0; 0 · ∞ must not make
        // the cost, the residual or the plan NaN.
        let z = [0.5, 0.0, 0.5];
        let c = [0.0, 1.0, 0.01, 1.0, 0.0, 0.81, 0.01, 0.81, 0.0];
        let opts = SinkhornOptions {
            reg: 1e-3,
            tol: 1e-9,
            max_iter: 50,
            epsilon_scaling: None,
            ..Default::default()
        };
        // The same problem without the zero-weight point.
        let two = symmetric_sinkhorn(&[0.5, 0.5], &[0.0, 0.01, 0.01, 0.0], &opts).unwrap();
        assert!(two.converged);
        for r in [
            sinkhorn(&z, &z, &c, &opts).unwrap(),
            symmetric_sinkhorn(&z, &c, &opts).unwrap(),
        ] {
            assert!(r.f.iter().all(|x| x.is_finite()), "f = {:?}", r.f);
            assert!(r.converged, "err = {}", r.marginal_error);
            let rel = (r.transport_cost - two.transport_cost).abs() / two.transport_cost;
            assert!(
                rel < 1e-12,
                "cost = {} vs {}",
                r.transport_cost,
                two.transport_cost
            );
            assert!((r.f[0] - two.f[0]).abs() < 1e-12 && (r.f[2] - two.f[1]).abs() < 1e-12);
            let plan = r.plan(&z, &z, &c, opts.reg).unwrap();
            assert!(plan.iter().all(|p| p.is_finite()), "plan = {plan:?}");
            assert!(plan[3..6].iter().all(|&p| p == 0.0));
        }
        let (d, xy, xx, yy) = sinkhorn_divergence(&z, &z, &c, &c, &c, &opts).unwrap();
        assert!(
            xy.is_finite() && xy == xx && xx == yy && d == 0.0,
            "S = {d}"
        );
        // Balanced kernel scaling: K̂_11 = exp((f_1 + g_1) / ε) overflows too.
        let b = [0.4, 0.0, 0.6];
        let r = sinkhorn(&z, &b, &c, &opts).unwrap();
        let two = sinkhorn(&[0.5, 0.5], &[0.4, 0.6], &[0.0, 0.01, 0.01, 0.0], &opts).unwrap();
        let rel = (r.transport_cost - two.transport_cost).abs() / two.transport_cost;
        assert!(
            rel < 1e-12,
            "cost = {} vs {}",
            r.transport_cost,
            two.transport_cost
        );
        assert!((r.marginal_error - two.marginal_error).abs() < 1e-12);
        assert!(r
            .plan(&z, &b, &c, opts.reg)
            .unwrap()
            .iter()
            .all(|p| p.is_finite()));
        // With ε-scaling, the halved coarse kernels overflow as well.
        let scaled = SinkhornOptions {
            epsilon_scaling: Some(0.5),
            max_iter: 1000,
            ..opts.clone()
        };
        for r in [
            sinkhorn(&z, &z, &c, &scaled).unwrap(),
            sinkhorn(&z, &b, &c, &scaled).unwrap(),
        ] {
            assert!(
                r.converged && r.transport_cost.is_finite(),
                "err = {}",
                r.marginal_error
            );
        }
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

#[cfg(test)]
mod dual_tests {
    use super::*;

    #[test]
    fn generalized_kl_at_returned_potentials() {
        // Feydy et al. (8–9), Séjourné et al. (7).
        let a = [1.];
        let opts = SinkhornOptions {
            reg: 1.,
            max_iter: 0,
            epsilon_scaling: None,
            ..Default::default()
        };
        let expected = |c: f64| 1. - (-c).exp();
        for method in [Method::SinkhornKnopp, Method::SinkhornStabilized] {
            let options = SinkhornOptions {
                method,
                ..opts.clone()
            };
            for r in [
                sinkhorn(&a, &a, &[1.], &options).unwrap(),
                symmetric_sinkhorn(&a, &[1.], &options).unwrap(),
            ] {
                assert!(
                    (r.dual_value - expected(1.)).abs() < 1e-15,
                    "{}",
                    r.dual_value
                );
            }
            // Different shapes avoid the automatic symmetric fast path.
            let cross = sinkhorn(&a, &[0.25, 0.75], &[1., 1.], &options).unwrap();
            assert!((cross.dual_value - expected(1.)).abs() < 1e-15);
            let div = sinkhorn_divergence_dual(&a, &a, &[1.], &[2.], &[3.], &options).unwrap();
            assert!((div - (expected(1.) - 0.5 * (expected(2.) + expected(3.)))).abs() < 1e-15);
            let full = SinkhornOptions {
                max_iter: 100,
                ..options
            };
            let r = sinkhorn(&[2.], &[2.], &[0.], &full).unwrap();
            assert!((r.dual_value - (2. - 2. * 2_f64.ln())).abs() < 1e-12);
        }
        let huge = [1e200];
        assert!(sinkhorn_divergence_dual(&huge, &huge, &[1.], &[2.], &[3.], &opts).is_err());
    }
}
