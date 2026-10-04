//! Entropic Wasserstein barycenters on a fixed support.
//!
//! Given histograms `b_1..b_K` on a common support with cost `C` (n×n) and
//! weights `λ`, find `p = argmin Σ_k λ_k OT_ε(p, b_k)`. Solved by **iterative
//! Bregman projections** (Benamou, Carlier, Cuturi, Nenna, Peyré 2015, SISC
//! 37(2), arXiv:1412.5154, Prop. 2 / Alg. 1), in the log domain:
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
//! The iteration is written so that each of the K sub-problems is independent
//! (batched on the GPU), followed by one reduction over k.
//!
//! **Debiased status (experimental).** On 1-D fixtures with ε ≳ 0.05·diam²
//! the debiased fixed-point iteration drifts for > 10⁵ iterations, both here
//! and in POT's `barycenter_debiased` (checked 2026-09-15 with `stopThr=0`:
//! POT's output still moves by 2e-2 between 20k and 60k iterations). So there
//! is no independent oracle for `debiased = true`; it is tested on invariants
//! only (single-histogram fixed point, symmetry, mass) and `converged` must be
//! consulted. See docs/ROADMAP.md (M2) for the planned convergence study.

use crate::fastmath;
use crate::util::{check_cost, check_weights, safe_ln};
use crate::OtError;

/// Options for the barycenter solver.
#[derive(Clone, Debug)]
pub struct BarycenterOptions {
    /// Entropic regularisation ε > 0.
    pub reg: f64,
    /// Maximum IBP iterations.
    pub max_iter: usize,
    /// Stop when `‖p_new − p‖₁ ≤ tol`.
    pub tol: f64,
    /// Debiased barycenter (Janati et al. 2020). **Experimental.** Off = plain IBP (POT-compatible, under the 1e-7 oracle); `true` is not under that claim.
    pub debiased: bool,
}

impl Default for BarycenterOptions {
    fn default() -> Self {
        Self {
            reg: 0.1,
            max_iter: 10_000,
            tol: 1e-10,
            debiased: false,
        }
    }
}

/// Result of the barycenter solver.
#[derive(Clone, Debug)]
pub struct BarycenterResult {
    /// The barycenter histogram (length n, sums to the common mass).
    pub barycenter: Vec<f64>,
    /// Iterations used.
    pub iterations: usize,
    /// Converged flag.
    pub converged: bool,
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
    if n == 0 {
        return Err(OtError::Empty("support"));
    }
    if hists.len() % n != 0 || hists.is_empty() {
        return Err(OtError::Shape {
            expected: n,
            got: hists.len(),
            what: "hists",
        });
    }
    let k = hists.len() / n;
    if weights.len() != k {
        return Err(OtError::Shape {
            expected: k,
            got: weights.len(),
            what: "weights",
        });
    }
    let sw = check_weights(weights, "weights")?;
    check_cost(cost, n, n)?;
    if !(opts.reg > 0.0) {
        return Err(OtError::InvalidParameter("reg", opts.reg));
    }
    let lam: Vec<f64> = weights.iter().map(|w| w / sw).collect();
    let mut log_b = Vec::with_capacity(k * n);
    for kk in 0..k {
        check_weights(&hists[kk * n..(kk + 1) * n], "hists")?;
        for i in 0..n {
            log_b.push(safe_ln(hists[kk * n + i]));
        }
    }
    let eps = opts.reg;
    let inv = 1.0 / eps;
    // log K = -C/ε (reference measure = counting, matching POT's convention),
    // and its transpose so that the Kᵀu products also read contiguous rows.
    let log_k: Vec<f64> = cost.iter().map(|&c| -c * inv).collect();
    let mut log_kt = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            log_kt[j * n + i] = log_k[i * n + j];
        }
    }
    // LSE_j(row_j + v_j) with the vectorised exp (`buf` is scratch).
    let lse = |row: &[f64], v: &[f64], buf: &mut [f64]| -> f64 {
        for ((x, &r), &vj) in buf.iter_mut().zip(row).zip(v) {
            *x = r + vj;
        }
        fastmath::logsumexp_in_place(buf)
    };
    // log u_k, log v_k (K × n), log p, log d
    let mut log_u = vec![0.0; k * n];
    let mut log_v = vec![0.0; k * n];
    let mut log_p = vec![0.0; n];
    let mut log_d = vec![0.0; n];
    let mut ktu = vec![0.0; k * n]; // log(Kᵀ u_k)
    let mut buf = vec![0.0; n];
    let mut p_prev = vec![f64::NAN; n];
    let mut iters = 0;
    let mut converged = false;
    for _ in 0..opts.max_iter {
        // u_k = b_k / (K v_k)  →  log u = log b − LSE_j(log K_ij + log v_j)
        for kk in 0..k {
            let lv = &log_v[kk * n..(kk + 1) * n];
            for i in 0..n {
                log_u[kk * n + i] =
                    log_b[kk * n + i] - lse(&log_k[i * n..(i + 1) * n], lv, &mut buf);
            }
        }
        // log(Kᵀ u_k)_j = LSE_i(log K_ij + log u_i)
        for kk in 0..k {
            let lu = &log_u[kk * n..(kk + 1) * n];
            for j in 0..n {
                ktu[kk * n + j] = lse(&log_kt[j * n..(j + 1) * n], lu, &mut buf);
            }
        }
        // log p = Σ_k λ_k (log v_k + log Kᵀu_k)   [+ log d if debiased, without the v factor]
        for j in 0..n {
            let mut s = 0.0;
            for kk in 0..k {
                s += lam[kk]
                    * if opts.debiased {
                        ktu[kk * n + j]
                    } else {
                        log_v[kk * n + j] + ktu[kk * n + j]
                    };
            }
            log_p[j] = if opts.debiased { log_d[j] + s } else { s };
        }
        // v_k = p / (Kᵀ u_k)
        for kk in 0..k {
            for j in 0..n {
                log_v[kk * n + j] = log_p[j] - ktu[kk * n + j];
            }
        }
        if opts.debiased {
            // d ← sqrt(d ∘ p / (K d)) in log form: log d ← ½ (log d + log p − LSE_j(log K_ij + log d_j))
            let mut new_d = vec![0.0; n];
            for i in 0..n {
                new_d[i] =
                    0.5 * (log_d[i] + log_p[i] - lse(&log_k[i * n..(i + 1) * n], &log_d, &mut buf));
            }
            log_d = new_d;
        }
        iters += 1;
        let mut delta = 0.0;
        for j in 0..n {
            let pj = log_p[j].exp();
            if p_prev[j].is_finite() {
                delta += (pj - p_prev[j]).abs();
            } else {
                delta = f64::INFINITY;
            }
            p_prev[j] = pj;
        }
        if delta <= opts.tol {
            converged = true;
            break;
        }
    }
    Ok(BarycenterResult {
        barycenter: p_prev,
        iterations: iters,
        converged,
    })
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
