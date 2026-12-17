use topolab_ot::barycenter::{barycenter, BarycenterOptions};
use topolab_ot::gromov::{entropic_gromov_wasserstein, EntropicGromovWassersteinOptions};

const H: [f64; 2] = [0.5, 0.5];
const C: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

#[test]
fn barycenter_requires_finite_controls_and_common_mass() {
    assert!(barycenter(
        &H,
        2,
        &[1e308; 4],
        &[1.0],
        &BarycenterOptions {
            reg: 1e-308,
            ..Default::default()
        }
    )
    .is_err());
    for reg in [f64::INFINITY, f64::NAN] {
        assert!(barycenter(
            &H,
            2,
            &C,
            &[1.0],
            &BarycenterOptions {
                reg,
                ..Default::default()
            }
        )
        .is_err());
    }
    for tol in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(barycenter(
            &H,
            2,
            &C,
            &[1.0],
            &BarycenterOptions {
                tol,
                ..Default::default()
            }
        )
        .is_err());
    }
    assert!(barycenter(&[1.0, 0.0, 1.0, 1.0], 2, &C, &H, &Default::default()).is_err());
}

#[test]
fn barycenter_stopping_has_a_marginal_certificate() {
    for debiased in [false, true] {
        let r = barycenter(
            &[0.8, 0.2, 0.2, 0.8],
            2,
            &C,
            &[1.0, 0.0],
            &BarycenterOptions {
                reg: 0.5,
                tol: 1e-12,
                debiased,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r.converged && r.change <= 1e-12 && r.residual <= 1e-12);
        let starved = barycenter(
            &[0.9, 0.1, 0.2, 0.8],
            2,
            &C,
            &[0.6, 0.4],
            &BarycenterOptions {
                reg: 0.5,
                max_iter: 1,
                debiased,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!starved.converged && starved.change.is_infinite() && starved.residual.is_finite());
    }
}

#[test]
fn gw_initial_plan_and_mass_are_feasible_and_starts_can_differ() {
    let zero = entropic_gromov_wasserstein(
        &C,
        &[1.0, 1.0],
        &C,
        &[1.0, 1.0],
        &EntropicGromovWassersteinOptions {
            max_iter: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(zero.plan, vec![0.5; 4]);
    assert!(!zero.converged && zero.change.is_infinite() && zero.marginal_error == 0.0);
    let product = entropic_gromov_wasserstein(&C, &H, &C, &H, &Default::default()).unwrap();
    let aligned = entropic_gromov_wasserstein(
        &C,
        &H,
        &C,
        &H,
        &EntropicGromovWassersteinOptions {
            initial_plan: Some(vec![0.5, 0.0, 0.0, 0.5]),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        product.converged
            && aligned.converged
            && product.gw_discrepancy > aligned.gw_discrepancy + 0.1
    );
    assert!(aligned.marginal_error <= 1e-12);
}

#[test]
fn gw_rejects_invalid_options_structures_and_initial_couplings() {
    assert!(entropic_gromov_wasserstein(
        &[0.0, 1e308, 1e308, 0.0],
        &H,
        &C,
        &H,
        &Default::default()
    )
    .is_err());
    for reg in [f64::NAN, f64::INFINITY] {
        assert!(entropic_gromov_wasserstein(
            &C,
            &H,
            &C,
            &H,
            &EntropicGromovWassersteinOptions {
                reg,
                ..Default::default()
            }
        )
        .is_err());
    }
    for tol in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(entropic_gromov_wasserstein(
            &C,
            &H,
            &C,
            &H,
            &EntropicGromovWassersteinOptions {
                tol,
                ..Default::default()
            }
        )
        .is_err());
    }
    assert!(
        entropic_gromov_wasserstein(&[0.0, 2.0, 1.0, 0.0], &H, &C, &H, &Default::default())
            .is_err()
    );
    for initial in [
        vec![1.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![f64::NAN, 0.0, 0.0, 0.5],
        vec![-0.5, 1.0, 1.0, -0.5],
    ] {
        assert!(entropic_gromov_wasserstein(
            &C,
            &H,
            &C,
            &H,
            &EntropicGromovWassersteinOptions {
                initial_plan: Some(initial),
                ..Default::default()
            }
        )
        .is_err());
    }
}

#[test]
fn gw_outer_stopping_cannot_hide_an_unconverged_inner_solve() {
    let r = entropic_gromov_wasserstein(
        &C,
        &[0.8, 0.2],
        &[0.0, 2.0, 2.0, 0.0],
        &[0.3, 0.7],
        &EntropicGromovWassersteinOptions {
            reg: 0.01,
            max_iter: 2,
            inner_max_iter: 0,
            tol: 10.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!r.converged && r.marginal_error > 1e-12);
}

/// Three points on a line against three in the plane (the guide's example):
/// the plan stops moving within a few outer steps, and `converged` must then
/// report the documented criterion, an f64 step within `tol` with a plan
/// feasible to `tol`. A floor of 1e-12 on the inner tolerance, a tenth of a
/// vanishing step, kept it false for ε = 0.05, 0.1, 0.25 and 0.3 until
/// `max_iter` ran out. At ε = 0.4 the plan is a near-permutation whose blocks
/// exchange mass through entries of about 2e-8, and Sinkhorn leaves an L¹
/// marginal error near 2e-7: `converged` stays false there because the plan
/// is not feasible to `tol`, not because of the step.
#[test]
fn gw_converged_reports_a_stopped_feasible_plan() {
    let x = [0.0f64, 1.0, 3.0];
    let y = [(0.0f64, 0.0f64), (2.0, 0.0), (0.0, 1.0)];
    let mut d1 = vec![0.0; 9];
    let mut d2 = vec![0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            d1[i * 3 + j] = (x[i] - x[j]).abs();
            d2[i * 3 + j] = (y[i].0 - y[j].0).hypot(y[i].1 - y[j].1);
        }
    }
    let w = [1.0 / 3.0; 3];
    let tol = EntropicGromovWassersteinOptions::default().tol;
    for reg in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0] {
        let r = entropic_gromov_wasserstein(
            &d1,
            &w,
            &d2,
            &w,
            &EntropicGromovWassersteinOptions {
                reg,
                ..Default::default()
            },
        )
        .unwrap();
        let stopped_and_feasible = r.change <= tol && r.marginal_error <= tol;
        assert_eq!(r.converged, stopped_and_feasible, "reg {reg}: {r:?}");
        assert_eq!(r.converged, reg != 0.4, "reg {reg}: {r:?}");
        if r.converged {
            assert!(r.iterations < 1000, "reg {reg}: {}", r.iterations);
        }
    }
}

/// The certified stop also holds after plain IBP falls back to a log-domain
/// iteration (C ≥ 5 at ε = 5e-3: every entry of exp(−C/ε) underflows), with
/// and without a problem of weight 0.
#[test]
fn barycenter_certifies_after_a_log_domain_fallback() {
    let n = 12;
    let grid = |i: usize, j: usize| ((i as f64 - j as f64) / (n - 1) as f64).powi(2);
    let cost: Vec<f64> = (0..n * n).map(|e| grid(e / n, e % n) + 5.0).collect();
    let bump = |centre: f64, width: f64| -> Vec<f64> {
        let v: Vec<f64> = (0..n)
            .map(|i| (-0.5 * ((i as f64 / (n - 1) as f64 - centre) / width).powi(2)).exp())
            .collect();
        let s: f64 = v.iter().sum();
        v.iter().map(|x| x / s).collect()
    };
    let hists = [bump(0.3, 0.2), bump(0.6, 0.15)].concat();
    for weights in [[0.5, 0.5], [1.0, 0.0]] {
        let r = barycenter(
            &hists,
            n,
            &cost,
            &weights,
            &BarycenterOptions {
                reg: 5e-3,
                tol: 1e-12,
                max_iter: 100_000,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r.converged && r.change <= 1e-12 && r.residual <= 1e-12);
        assert!((r.barycenter.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
}
