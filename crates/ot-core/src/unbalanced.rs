//! Unbalanced entropic OT with KL marginal penalties.
//!
//! ```text
//! min_P ⟨P, C⟩ + ε KL(P | a ⊗ b) + ρ KL(P1 | a) + ρ KL(Pᵀ1 | b)
//! ```
//!
//! Chizat, Peyré, Schmitzer, Vialard 2018, *Scaling algorithms for unbalanced
//! optimal transport problems*, Math. Comp. 87 (arXiv:1607.05816), Table 1
//! (KL "proxdiv"): the balanced log-domain update is damped by `ρ/(ρ+ε)`:
//!
//! ```text
//! f_i ← −(ρ/(ρ+ε)) ε LSE_j[ log b_j + (g_j − C_ij)/ε ]
//! g_j ← −(ρ/(ρ+ε)) ε LSE_i[ log a_i + (f_i − C_ij)/ε ]
//! ```
//!
//! `ρ → ∞` recovers balanced Sinkhorn; as `ρ → 0` the damping factor
//! vanishes, `f, g → 0` and the plan tends to `a_i b_j e^{−C_ij/ε}` (the
//! marginals no longer constrain it). Masses of
//! `a` and `b` may differ. Convergence is a contraction with rate ≤ ρ/(ρ+ε),
//! strictly faster than the balanced case.
//!
//! The plan uses the reference measure `a ⊗ b`, i.e. `P_ij = a_i b_j
//! exp((f_i + g_j − C_ij)/ε)`; this is the same plan as POT's
//! `sinkhorn_unbalanced` with `reg_m = ρ` (POT's `u, v` absorb `a, b`).
//!
//! **Transported mass.** At the optimum, with `M₀ = (Σa Σb)^{(ε+ρ)/(ε+2ρ)}`
//! and the costs on the support of `a ⊗ b` in `[κ₀, κ₁]`,
//! `M₀ e^{−κ₁/(ε+2ρ)} ≤ Σ_ij P_ij ≤ M₀ e^{−κ₀/(ε+2ρ)}`, with equality for
//! constant costs (derivation in `tests/property.rs`, `check_unbalanced_case`).
//! The mass is therefore not capped by `Σa` or `Σb`: zero costs give `M₀`,
//! which exceeds both when `ρ ≪ ε` and both masses exceed 1.
//!
//! **Iterations.** As in [`crate::sinkhorn`], the updates run on the
//! stabilised kernel `K̂_ij = exp((f̂_i + ĝ_j − C_ij)/ε)` with `f = f̂ + ε ln u`
//! (Schmitzer 2019, arXiv:1610.06519, with Chizat et al.'s proxdiv): writing
//! `s_i = Σ_j K̂_ij b_j v_j`, the damped update above is
//! `f_i ← d (f̂_i − ε ln s_i)`, `d = ρ/(ρ+ε)`, i.e. `u_i ← e^{(d−1) f̂_i/ε} s_i^{−d}`.
//! One pass over `K̂` updates `u` and accumulates `K̂ᵀ(a∘u)` for `v`; there is
//! no `exp` per entry. Scalings are absorbed at every ε level and whenever
//! they leave `[1/τ, τ]`; a sweep in which a kernel row or column vanishes is
//! redone in the log domain.
//!
//! **ε-scaling here is a cheap warm start, not a solve.** The damped
//! iteration contracts at rate at most `ρ/(ρ+ε)` (Chizat et al. 2018, §4.2),
//! and its slowest mode is a common shift of `f` and `g` (the transported
//! mass), which a coarser level does not get right: at `ε = 0.05`, `ρ = 1`,
//! `n = 1024` the target level needs 98 sweeps after converged coarse levels
//! and 120 from zero. Coarse levels therefore stop once the potentials move
//! by less than `ε/10` per sweep, and halving ε reuses the kernel
//! (`kernel::Kernel::halve_eps`), so the schedule costs a few sweeps
//! per level instead of converging each level to `tol`.

use crate::kernel::{self, Kernel};
use crate::relax::{self, Relax};
use crate::sinkhorn::{plan_stats, LogState};
use crate::util::{check_balanced, check_cost, check_tolerance, check_weights};
use crate::OtError;

/// Options for the unbalanced solver.
#[derive(Clone, Debug)]
pub struct UnbalancedOptions {
    /// Entropic regularisation ε > 0.
    pub reg: f64,
    /// Marginal relaxation weight ρ > 0. Larger values enforce the marginals more strongly. For the GeomLoss convention with exponent p, ρ = reachᵖ. `∞` is
    /// balanced, so `a` and `b` must then have equal mass (up to `MASS_TOL`).
    pub reg_m: f64,
    /// Maximum sweeps at the final ε.
    pub max_iter: usize,
    /// Stop when a sweep at the final ε moves no potential by more than
    /// `tol · ε`: `max(|f_new − f|, |g_new − g|) ≤ tol · ε` (a fixed-point
    /// residual; the marginals are penalised, not prescribed).
    pub tol: f64,
    /// ε-scaling ratio (see [`crate::sinkhorn::SinkhornOptions`]); `None` disables.
    pub epsilon_scaling: Option<f64>,
    /// Over-relax the damped updates at the target ε (monotone safeguard,
    /// adaptive ω; see the private module `relax`). Same fixed point and stopping rule.
    pub overrelaxation: bool,
}

impl Default for UnbalancedOptions {
    fn default() -> Self {
        Self {
            reg: 0.1,
            reg_m: 1.0,
            max_iter: 10_000,
            tol: 1e-10,
            epsilon_scaling: Some(0.5),
            overrelaxation: true,
        }
    }
}

/// Result of the unbalanced solver.
#[derive(Clone, Debug)]
pub struct UnbalancedResult {
    /// Source potential.
    pub f: Vec<f64>,
    /// Target potential.
    pub g: Vec<f64>,
    /// `⟨P, C⟩`.
    pub transport_cost: f64,
    /// Total transported mass `Σ_ij P_ij`.
    pub mass: f64,
    /// Sweeps performed.
    pub iterations: usize,
    /// Whether a sweep at the final ε moved no potential by more than
    /// `tol · ε` within `max_iter` sweeps there, with a finite
    /// `transport_cost`, `mass` and potentials (all of them), and potentials
    /// that resolve ε (`max |f_i| + max |g_j| < 2⁵² ε` over the points of
    /// positive weight; see `resolves`).
    pub converged: bool,
}

impl UnbalancedResult {
    /// Materialise the dense plan `P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)`
    /// (an entry of a zero-weight point is 0), as
    /// [`plan_from_potentials`](crate::sinkhorn::plan_from_potentials): an
    /// [`OtError::Shape`] when `a`, `b` or `cost` do not have the lengths of
    /// this result's potentials.
    pub fn plan(&self, a: &[f64], b: &[f64], cost: &[f64], reg: f64) -> Result<Vec<f64>, OtError> {
        crate::sinkhorn::plan_from_potentials(a, b, cost, &self.f, &self.g, reg)
    }
}

/// Solve KL-unbalanced entropic OT.
pub fn sinkhorn_unbalanced(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    opts: &UnbalancedOptions,
) -> Result<UnbalancedResult, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(11);
    let n = a.len();
    let m = b.len();
    let sa = check_weights(a, "a")?;
    let sb = check_weights(b, "b")?;
    check_cost(cost, n, m)?;
    check_tolerance(opts.tol)?;
    kernel::check_reg(opts.reg)?;
    if !(opts.reg_m > 0.0) {
        return Err(OtError::InvalidParameter {
            name: "reg_m",
            value: opts.reg_m,
            valid: "positive (Infinity for balanced OT)",
        });
    }
    // ρ = ∞ is balanced Sinkhorn, which has no fixed point for unequal
    // masses: the potentials drift by a constant every sweep.
    if opts.reg_m == f64::INFINITY {
        check_balanced(sa, sb)?;
    }
    kernel::check_ratio(opts.epsilon_scaling)?;
    // The skipped schedule is not run if the single level stalls (as balanced
    // `crate::sinkhorn` does): a finite ρ contracts at rate at most ρ/(ρ+ε)
    // (module notes); for ρ = ∞, call the balanced solver.
    let (schedule, _) =
        kernel::schedule_for(cost, opts.reg, opts.epsilon_scaling, opts.overrelaxation)?;
    let state = LogState::new(a, b, cost);
    let mut f = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
    let mut g = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
    let mut s = Unbalanced::new(&state, opts.reg_m);
    let (iterations, stopped) = s.run(&mut f, &mut g, &schedule, opts);
    let (transport_cost, _, mass) = plan_stats(&s.k, cost, a, &s.u, b, &s.v, &mut s.bv, &mut s.t);
    kernel::absorb(&mut f, &mut s.u, opts.reg);
    kernel::absorb(&mut g, &mut s.v, opts.reg);
    let converged = certified(stopped, transport_cost, mass, a, &f, b, &g, opts.reg);
    Ok(UnbalancedResult {
        f,
        g,
        transport_cost,
        mass,
        iterations,
        converged,
    })
}

/// Damped scaling iterations on the stabilised kernel.
struct Unbalanced<'s, 'a> {
    p: &'s LogState<'a>,
    rho: f64,
    k: Kernel,
    u: Vec<f64>,
    v: Vec<f64>,
    t: Vec<f64>,
    bv: Vec<f64>,
}

impl<'s, 'a> Unbalanced<'s, 'a> {
    fn new(p: &'s LogState<'a>, rho: f64) -> Self {
        let (n, m) = (p.a.len(), p.b.len());
        Self {
            p,
            rho,
            k: Kernel::new(n, m),
            u: memory_phase::capacity_repeat!(1.0, n, (n) as u64),
            v: memory_phase::capacity_repeat!(1.0, m, (m) as u64),
            t: memory_phase::capacity_repeat!(0.0, m, (m) as u64),
            bv: memory_phase::capacity_repeat!(0.0, m, (m) as u64),
        }
    }

    /// `ρ/(ρ+ε)`, and 1 for `ρ = ∞` (balanced).
    fn damping(&self, eps: f64) -> f64 {
        if self.rho.is_finite() {
            self.rho / (self.rho + eps)
        } else {
            1.0
        }
    }

    fn absorb(&mut self, f: &mut [f64], g: &mut [f64], eps: f64) {
        kernel::absorb(f, &mut self.u, eps);
        kernel::absorb(g, &mut self.v, eps);
    }

    fn rebuild(&mut self, f: &[f64], g: &[f64], eps: f64) {
        self.k.build(self.p.cost, f, g, eps, &mut self.bv);
    }

    /// `ε/ρ` (0 for `ρ = ∞`), the parameter of [`relax::gain_kl`].
    fn kappa(&self, eps: f64) -> f64 {
        if self.rho.is_finite() {
            eps / self.rho
        } else {
            0.0
        }
    }

    /// One damped sweep on the kernel, relaxed by `omega`; returns the
    /// fixed-point residual `max |f* − f|, |g* − g|` of the plain update, or
    /// `None` if a kernel row or column sum vanished.
    fn sweep(&mut self, f: &[f64], g: &[f64], eps: f64, d: f64, omega: f64) -> Option<f64> {
        let a = self.p.a;
        for ((x, &bj), &vj) in self.bv.iter_mut().zip(self.p.b).zip(&self.v) {
            *x = bj * vj;
        }
        let kappa = self.kappa(eps);
        // f_old = f̂ + ε ln u, f* = d (f̂ − ε ln s), f_new = f_old + ω (f* − f_old)
        // when that does not lower the dual term, u_new = e^{(f_new − f̂)/ε}.
        let relaxed = |old: f64, star: f64| -> f64 {
            if omega != 1.0 && relax::gain_kl((star - old) / eps, omega, kappa) {
                old + omega * (star - old)
            } else {
                star
            }
        };
        let u = &mut self.u;
        let mut delta = 0.0_f64;
        // A scaling that would underflow to 0 or overflow is not written:
        // the sweep stops (the scalings written so far are valid) and the
        // log-domain sweep takes the step, so no ln(0) or ln(∞) reaches the
        // potentials when they are absorbed.
        let rows_ok = self.k.fused(&self.bv, &mut self.t, |i, s| {
            if !(s > 0.0 && s.is_finite()) {
                return None;
            }
            let f_old = f[i] + eps * u[i].ln();
            let f_star = d * (f[i] - eps * s.ln());
            delta = max_or_nan(delta, (f_star - f_old).abs());
            let next = ((relaxed(f_old, f_star) - f[i]) / eps).exp();
            if !(next > 0.0 && next.is_finite()) {
                return None;
            }
            u[i] = next;
            Some(a[i] * u[i])
        });
        if !rows_ok {
            return None;
        }
        for ((v, &t), &gj) in self.v.iter_mut().zip(&self.t).zip(g) {
            if !(t > 0.0 && t.is_finite()) {
                return None;
            }
            let g_old = gj + eps * v.ln();
            let g_star = d * (gj - eps * t.ln());
            delta = max_or_nan(delta, (g_star - g_old).abs());
            let next = ((relaxed(g_old, g_star) - gj) / eps).exp();
            if !(next > 0.0 && next.is_finite()) {
                return None;
            }
            *v = next;
        }
        Some(delta)
    }

    /// The damped sweep in the log domain (a kernel row or column vanished).
    fn log_sweep(&mut self, f: &mut [f64], g: &mut [f64], eps: f64, d: f64) -> f64 {
        self.absorb(f, g, eps);
        let mut delta = 0.0_f64;
        let fnew = self.p.update_f_alloc(g, eps);
        for (x, &y) in f.iter_mut().zip(&fnew) {
            delta = max_or_nan(delta, (d * y - *x).abs());
            *x = d * y;
        }
        let gnew = self.p.update_g_alloc(f, eps);
        for (x, &y) in g.iter_mut().zip(&gnew) {
            delta = max_or_nan(delta, (d * y - *x).abs());
            *x = d * y;
        }
        self.rebuild(f, g, eps);
        delta
    }

    fn run(
        &mut self,
        f: &mut [f64],
        g: &mut [f64],
        schedule: &[f64],
        opts: &UnbalancedOptions,
    ) -> (usize, bool) {
        let n_levels = schedule.len();
        let mut iters = 0;
        let mut converged = false;
        let mut prev = schedule[0];
        for (li, &eps) in schedule.iter().enumerate() {
            let last = li + 1 == n_levels;
            let budget = if last {
                opts.max_iter
            } else {
                opts.max_iter.min(50)
            };
            let d = self.damping(eps);
            if li > 0 && !last && eps == 0.5 * prev {
                self.k.halve_eps(&self.u, &self.v);
                self.absorb(f, g, prev);
            } else {
                self.absorb(f, g, prev);
                self.rebuild(f, g, eps);
            }
            prev = eps;
            // Coarse levels are warm starts: they stop once the potentials
            // move by less than ε/10 per sweep (see the module notes).
            let lvl_tol = if last { opts.tol } else { opts.tol.max(0.1) };
            let mut relax = (last && opts.overrelaxation).then(Relax::new);
            for _ in 0..budget {
                let omega = relax.as_ref().map_or(1.0, Relax::omega);
                let delta = match self.sweep(f, g, eps, d, omega) {
                    Some(x) => x,
                    None => self.log_sweep(f, g, eps, d),
                };
                if let Some(r) = relax.as_mut() {
                    r.observe(delta);
                }
                iters += 1;
                if delta <= lvl_tol * eps {
                    if last {
                        converged = true;
                    }
                    break;
                }
                if kernel::out_of_range(&self.u) || kernel::out_of_range(&self.v) {
                    self.absorb(f, g, eps);
                    self.rebuild(f, g, eps);
                }
            }
        }
        (iters, converged)
    }
}

/// Potentials at least this many times ε (2⁵²) no longer resolve ε.
const RESOLUTION: f64 = 4_503_599_627_370_496.0;

/// A sweep that moved no potential (`stopped`) is a solution only if the
/// result is a number (the cost, the mass and every potential, those of
/// zero-weight points included) and the potentials resolve ε.
#[allow(clippy::too_many_arguments)]
fn certified(
    stopped: bool,
    cost: f64,
    mass: f64,
    a: &[f64],
    f: &[f64],
    b: &[f64],
    g: &[f64],
    eps: f64,
) -> bool {
    stopped
        && cost.is_finite()
        && mass.is_finite()
        && f.iter().chain(g).all(|x| x.is_finite())
        && resolves(a, f, b, g, eps)
}

/// Whether the potentials still resolve ε: `max |f_i| + max |g_j| <
/// 2⁵² ε` over the points of positive weight (`false` for a NaN). Beyond it the rounding of
/// `f_i + g_j` alone is of the order of ε, so the plan's exponent
/// `(f_i + g_j − C_ij)/ε` is not known to within one and a sweep can stop
/// moving the potentials (a rounding fixed point) far from the solution.
/// This happens for `ε / max C` below about 2⁻⁵², and when a very large
/// `ρ` with unequal masses drives the potentials far from the costs.
fn resolves(a: &[f64], f: &[f64], b: &[f64], g: &[f64], eps: f64) -> bool {
    let top = |w: &[f64], p: &[f64]| {
        w.iter()
            .zip(p)
            .filter(|&(&w, _)| w > 0.0)
            .fold(0.0_f64, |t, (_, &x)| max_or_nan(t, x.abs()))
    };
    top(a, f) + top(b, g) < RESOLUTION * eps
}

/// `a.max(b)`, but NaN if `b` is (`f64::max` drops a NaN operand, which
/// would let a NaN residual pass for convergence).
#[inline]
fn max_or_nan(a: f64, b: f64) -> f64 {
    if b > a || b.is_nan() {
        b
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sinkhorn::{sinkhorn, SinkhornOptions};

    #[test]
    fn large_reach_recovers_balanced() {
        let a = [0.2, 0.3, 0.5];
        let b = [0.6, 0.4];
        let c = [0.0, 1.0, 0.5, 0.5, 2.0, 0.1];
        let bal = sinkhorn(
            &a,
            &b,
            &c,
            &SinkhornOptions {
                reg: 0.2,
                tol: 1e-13,
                ..Default::default()
            },
        )
        .unwrap();
        let unb = sinkhorn_unbalanced(
            &a,
            &b,
            &c,
            &UnbalancedOptions {
                reg: 0.2,
                reg_m: 1e6,
                tol: 1e-13,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            (bal.transport_cost - unb.transport_cost).abs() < 1e-5,
            "{} vs {}",
            bal.transport_cost,
            unb.transport_cost
        );
        assert!((unb.mass - 1.0).abs() < 1e-5);
    }

    #[test]
    fn vanishing_kernel_sums_take_log_domain_sweeps_and_infinite_reach_is_balanced() {
        let a = [0.5, 0.5];
        let opts = UnbalancedOptions {
            reg: 1.0,
            reg_m: 1.0,
            tol: 1e-12,
            epsilon_scaling: None,
            ..Default::default()
        };
        // row 0 of exp(−C/ε) underflows, then column 1 does
        for c in [[5000.0, 5000.0, 0.0, 1.0], [0.0, 5000.0, 1.0, 5000.0]] {
            let r = sinkhorn_unbalanced(&a, &a, &c, &opts).unwrap();
            assert!(r.converged && r.mass.is_finite() && r.mass > 0.0);
            assert!(r.f.iter().chain(&r.g).all(|x| x.is_finite()));
        }
        // a large reach drives u_0 ≈ e^99 past τ: absorbed into f
        let c = [100.0, 101.0, 0.0, 1.0];
        let far = sinkhorn_unbalanced(
            &a,
            &[0.3, 0.7],
            &c,
            &UnbalancedOptions {
                reg_m: 100.0,
                ..opts.clone()
            },
        )
        .unwrap();
        assert!(far.converged);
        let f0 = far.f[0];
        assert!(f0 > 50.0, "f0 = {f0}");
        // ρ = ∞ is balanced Sinkhorn
        let b = [0.6, 0.4];
        let c = [0.0, 1.0, 0.5, 0.2];
        let inf = sinkhorn_unbalanced(
            &a,
            &b,
            &c,
            &UnbalancedOptions {
                reg: 0.2,
                reg_m: f64::INFINITY,
                tol: 1e-13,
                ..Default::default()
            },
        )
        .unwrap();
        let bal = sinkhorn(
            &a,
            &b,
            &c,
            &SinkhornOptions {
                reg: 0.2,
                tol: 1e-13,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(inf.converged && (inf.mass - 1.0).abs() < 1e-12);
        assert!((inf.transport_cost - bal.transport_cost).abs() < 1e-12);
    }

    #[test]
    fn overrelaxation_reaches_the_same_fixed_point_in_fewer_sweeps() {
        let n = 48;
        let a: Vec<f64> = (0..n)
            .map(|i| 0.02 + 0.01 * (i as f64 * 0.4).sin().abs())
            .collect();
        let b: Vec<f64> = (0..n)
            .map(|j| 0.015 + 0.01 * (j as f64 * 0.23).cos().abs())
            .collect();
        let c: Vec<f64> = (0..n * n)
            .map(|e| ((e / n) as f64 / n as f64 - 0.9 * (e % n) as f64 / n as f64 - 0.05).powi(2))
            .collect();
        // equal masses for the balanced case (ρ = ∞)
        let sb: f64 = b.iter().sum::<f64>() / a.iter().sum::<f64>();
        let b_eq: Vec<f64> = b.iter().map(|x| x / sb).collect();
        for (reg, reg_m) in [(0.02, 1.0), (0.01, 10.0), (0.05, f64::INFINITY)] {
            let b = if reg_m == f64::INFINITY { &b_eq } else { &b };
            let plain = UnbalancedOptions {
                reg,
                reg_m,
                tol: 1e-12,
                max_iter: 100_000,
                overrelaxation: false,
                ..Default::default()
            };
            let r0 = sinkhorn_unbalanced(&a, b, &c, &plain).unwrap();
            let r1 = sinkhorn_unbalanced(
                &a,
                b,
                &c,
                &UnbalancedOptions {
                    overrelaxation: true,
                    ..plain.clone()
                },
            )
            .unwrap();
            assert!(r0.converged && r1.converged, "ρ {reg_m}");
            assert!(
                r1.iterations < r0.iterations,
                "ρ {reg_m}: {} vs {}",
                r1.iterations,
                r0.iterations
            );
            let (p0, p1) = (
                r0.plan(&a, b, &c, reg).unwrap(),
                r1.plan(&a, b, &c, reg).unwrap(),
            );
            let dp = p0
                .iter()
                .zip(&p1)
                .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(dp < 1e-11, "ρ {reg_m}: plan diff {dp}");
            assert!((r0.mass - r1.mass).abs() < 1e-11);
        }
    }

    #[test]
    fn convergence_needs_every_potential_finite_and_resolving_eps() {
        let inf = f64::INFINITY;
        let ok = |f: &[f64], g: &[f64]| certified(true, 1.0, 1.0, &[1.0, 0.0], f, &[1.0], g, 1.0);
        assert!(ok(&[0.5, -3.0], &[0.25]));
        // a zero-weight potential that is not finite (the plan and the
        // statistics skip that point, so nothing else would notice)
        assert!(!ok(&[0.5, inf], &[0.25]));
        assert!(!ok(&[0.5, f64::NAN], &[0.25]));
        assert!(!ok(&[0.5, 0.0], &[-inf]));
        // a NaN at a positive weight fails the resolution test itself
        assert!(!resolves(&[1.0], &[f64::NAN], &[1.0], &[0.0], 1.0));
        assert!(!resolves(
            &[1.0, 1.0],
            &[f64::NAN, 1.0],
            &[1.0],
            &[0.0],
            1.0
        ));
        assert!(resolves(&[1.0], &[1e15], &[1.0], &[-1e15], 1.0));
        assert!(!resolves(&[1.0], &[3e15], &[1.0], &[-3e15], 1.0));
        // and the result itself
        assert!(!certified(
            false,
            1.0,
            1.0,
            &[1.0],
            &[0.0],
            &[1.0],
            &[0.0],
            1.0
        ));
        assert!(!certified(
            true,
            inf,
            1.0,
            &[1.0],
            &[0.0],
            &[1.0],
            &[0.0],
            1.0
        ));
        assert!(!certified(
            true,
            1.0,
            f64::NAN,
            &[1.0],
            &[0.0],
            &[1.0],
            &[0.0],
            1.0
        ));
    }

    #[test]
    fn mass_is_monotone_in_reach() {
        let a = [1.0, 2.0];
        let b = [0.5, 0.5, 0.5];
        let c = [0.0, 1.0, 2.0, 1.0, 0.0, 1.0];
        let mut prev = 0.0;
        for &rho in &[0.01, 0.1, 1.0, 10.0] {
            let r = sinkhorn_unbalanced(
                &a,
                &b,
                &c,
                &UnbalancedOptions {
                    reg: 0.1,
                    reg_m: rho,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(
                r.mass >= prev - 1e-9,
                "mass not monotone: {} < {prev}",
                r.mass
            );
            prev = r.mass;
        }
    }
}
