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
//! `ρ → ∞` recovers balanced Sinkhorn; `ρ → 0` gives the zero plan. Masses of
//! `a` and `b` may differ. Convergence is a contraction with rate ≤ ρ/(ρ+ε),
//! strictly faster than the balanced case.
//!
//! The plan uses the reference measure `a ⊗ b`, i.e. `P_ij = a_i b_j
//! exp((f_i + g_j − C_ij)/ε)`; this is the same plan as POT's
//! `sinkhorn_unbalanced` with `reg_m = ρ` (POT's `u, v` absorb `a, b`).

use crate::util::{check_cost, check_weights, logsumexp, max_abs, safe_ln};
use crate::OtError;

/// Options for the unbalanced solver.
#[derive(Clone, Debug)]
pub struct UnbalancedOptions {
    /// Entropic regularisation ε > 0.
    pub reg: f64,
    /// Marginal relaxation ρ > 0 ("reach"). Larger = closer to balanced.
    pub reg_m: f64,
    /// Maximum sweeps at the final ε.
    pub max_iter: usize,
    /// Stop when `max |f_new − f| ≤ tol · ε` (fixed-point residual; marginals are not prescribed).
    pub tol: f64,
    /// ε-scaling ratio (see [`crate::sinkhorn::SinkhornOptions`]); `None` disables.
    pub epsilon_scaling: Option<f64>,
}

impl Default for UnbalancedOptions {
    fn default() -> Self {
        Self {
            reg: 0.1,
            reg_m: 1.0,
            max_iter: 10_000,
            tol: 1e-10,
            epsilon_scaling: Some(0.5),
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
    /// Whether the fixed-point residual fell below `tol · ε`.
    pub converged: bool,
}

impl UnbalancedResult {
    /// Materialise the dense plan.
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

/// Solve KL-unbalanced entropic OT.
pub fn sinkhorn_unbalanced(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    opts: &UnbalancedOptions,
) -> Result<UnbalancedResult, OtError> {
    let n = a.len();
    let m = b.len();
    check_weights(a, "a")?;
    check_weights(b, "b")?;
    check_cost(cost, n, m)?;
    if !(opts.reg > 0.0) {
        return Err(OtError::InvalidParameter("reg", opts.reg));
    }
    if !(opts.reg_m > 0.0) {
        return Err(OtError::InvalidParameter("reg_m", opts.reg_m));
    }
    let log_a: Vec<f64> = a.iter().map(|&x| safe_ln(x)).collect();
    let log_b: Vec<f64> = b.iter().map(|&x| safe_ln(x)).collect();
    let mut f = vec![0.0; n];
    let mut g = vec![0.0; m];
    let mut buf = vec![0.0; n.max(m)];
    let mut schedule = Vec::new();
    if let Some(r) = opts.epsilon_scaling {
        if !(r > 0.0 && r < 1.0) {
            return Err(OtError::InvalidParameter("epsilon_scaling", r));
        }
        let mut e = max_abs(cost).max(opts.reg);
        while e > opts.reg * (1.0 + 1e-12) {
            schedule.push(e);
            e *= r;
        }
    }
    schedule.push(opts.reg);
    let rho = opts.reg_m;
    let mut iters = 0;
    let mut converged = false;
    let n_levels = schedule.len();
    for (li, &eps) in schedule.iter().enumerate() {
        let last = li + 1 == n_levels;
        let budget = if last {
            opts.max_iter
        } else {
            opts.max_iter.min(50)
        };
        let damp = rho / (rho + eps);
        let inv = 1.0 / eps;
        for _ in 0..budget {
            let mut delta = 0.0_f64;
            for i in 0..n {
                let row = &cost[i * m..(i + 1) * m];
                for j in 0..m {
                    buf[j] = log_b[j] + (g[j] - row[j]) * inv;
                }
                let nf = -damp * eps * logsumexp(&buf[..m]);
                delta = delta.max((nf - f[i]).abs());
                f[i] = nf;
            }
            // column update via running max / sum
            let mut mx = vec![f64::NEG_INFINITY; m];
            for i in 0..n {
                let row = &cost[i * m..(i + 1) * m];
                let fi = log_a[i] + f[i] * inv;
                for j in 0..m {
                    let v = fi - row[j] * inv;
                    if v > mx[j] {
                        mx[j] = v;
                    }
                }
            }
            let mut sm = vec![0.0; m];
            for i in 0..n {
                let row = &cost[i * m..(i + 1) * m];
                let fi = log_a[i] + f[i] * inv;
                for j in 0..m {
                    sm[j] += (fi - row[j] * inv - mx[j]).exp();
                }
            }
            for j in 0..m {
                let ng = if mx[j] == f64::NEG_INFINITY {
                    0.0
                } else {
                    -damp * eps * (mx[j] + sm[j].ln())
                };
                delta = delta.max((ng - g[j]).abs());
                g[j] = ng;
            }
            iters += 1;
            if delta <= opts.tol * eps {
                if last {
                    converged = true;
                }
                break;
            }
        }
    }
    let inv = 1.0 / opts.reg;
    let mut tc = 0.0;
    let mut mass = 0.0;
    for i in 0..n {
        let row = &cost[i * m..(i + 1) * m];
        for j in 0..m {
            let p = a[i] * b[j] * ((f[i] + g[j] - row[j]) * inv).exp();
            tc += p * row[j];
            mass += p;
        }
    }
    Ok(UnbalancedResult {
        f,
        g,
        transport_cost: tc,
        mass,
        iterations: iters,
        converged,
    })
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
