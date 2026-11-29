use topolab_ot::emd::{emd, EmdOptions};
use topolab_ot::sinkhorn::{
    sinkhorn, sinkhorn_divergence_dual, symmetric_sinkhorn, SinkhornOptions,
};
use topolab_ot::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use topolab_ot::OtError;

const H: [f64; 2] = [0.5, 0.5];
const C: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

#[test]
fn symmetric_entry_rejects_invalid_scaling_without_looping() {
    for ratio in [0.0, -0.5, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        let opts = SinkhornOptions {
            epsilon_scaling: Some(ratio),
            ..Default::default()
        };
        assert!(matches!(
            symmetric_sinkhorn(&H, &C, &opts),
            Err(OtError::InvalidParameter {
                name: "epsilon_scaling",
                ..
            })
        ));
    }
    for reg in [f64::NAN, f64::INFINITY] {
        assert!(matches!(
            symmetric_sinkhorn(
                &H,
                &C,
                &SinkhornOptions {
                    reg,
                    ..Default::default()
                }
            ),
            Err(OtError::InvalidParameter { name: "reg", .. })
        ));
    }
}
#[test]
fn epsilon_schedules_are_bounded_for_every_cpu_path() {
    let opts = SinkhornOptions {
        epsilon_scaling: Some(1.0 - 1e-12),
        ..Default::default()
    };
    for result in [
        sinkhorn(&H, &[0.4, 0.6], &C, &opts),
        symmetric_sinkhorn(&H, &C, &opts),
    ] {
        assert!(matches!(
            result,
            Err(OtError::InvalidParameter { name: "epsilon_scaling", valid, .. }) if valid.contains("1024 ε levels")
        ));
    }
    assert!(matches!(
        sinkhorn_unbalanced(
            &H,
            &H,
            &C,
            &UnbalancedOptions {
                epsilon_scaling: opts.epsilon_scaling,
                ..Default::default()
            }
        ),
        Err(OtError::InvalidParameter { name: "epsilon_scaling", valid, .. }) if valid.contains("1024 ε levels")
    ));
}
#[test]
fn stopping_tolerances_and_unbalanced_penalties_are_finite() {
    for tol in [-1.0, f64::NAN, f64::INFINITY] {
        let opts = SinkhornOptions {
            tol,
            ..Default::default()
        };
        assert!(matches!(
            sinkhorn(&H, &[0.4, 0.6], &C, &opts),
            Err(OtError::InvalidParameter { name: "tol", .. })
        ));
        assert!(matches!(
            symmetric_sinkhorn(&H, &C, &opts),
            Err(OtError::InvalidParameter { name: "tol", .. })
        ));
        assert!(matches!(
            sinkhorn_unbalanced(
                &H,
                &H,
                &C,
                &UnbalancedOptions {
                    tol,
                    ..Default::default()
                }
            ),
            Err(OtError::InvalidParameter { name: "tol", .. })
        ));
    }
    assert!(matches!(
        sinkhorn_unbalanced(
            &H,
            &H,
            &C,
            &UnbalancedOptions {
                reg: f64::INFINITY,
                ..Default::default()
            }
        ),
        Err(OtError::InvalidParameter { name: "reg", .. })
    ));
    // An infinite reach is balanced OT since the 2026-10-04 performance work
    // (it used to produce NaN, which the audit rejected): with equal masses it
    // is balanced Sinkhorn, and with unequal masses, which have no balanced
    // coupling, it is refused like a balanced problem instead of drifting.
    let infinite = UnbalancedOptions {
        reg_m: f64::INFINITY,
        tol: 1e-12,
        ..Default::default()
    };
    let r = sinkhorn_unbalanced(&H, &[0.3, 0.7], &C, &infinite).unwrap();
    let balanced = sinkhorn(
        &H,
        &[0.3, 0.7],
        &C,
        &SinkhornOptions {
            tol: 1e-12,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged && r.f.iter().chain(&r.g).all(|x| x.is_finite()));
    assert!((r.mass - 1.0).abs() < 1e-12);
    assert!((r.transport_cost - balanced.transport_cost).abs() < 1e-12);
    assert!(matches!(
        sinkhorn_unbalanced(&H, &[0.5, 1.0], &C, &infinite),
        Err(OtError::MassMismatch { .. })
    ));
}
#[test]
fn overflowing_total_mass_is_rejected_before_solving() {
    let weights = [1e308, 1e308];
    assert!(matches!(
        emd(&weights, &weights, &C, &EmdOptions::default()),
        Err(OtError::InvalidWeights("a"))
    ));
    assert!(matches!(
        emd(&H, &weights, &C, &EmdOptions::default()),
        Err(OtError::InvalidWeights("b"))
    ));
}
#[test]
fn dual_divergence_agrees_with_independent_entropic_primal_objectives() {
    let a = [0.25, 0.75];
    let b = [0.6, 0.4];
    let xy = [0.0, 4.0, 1.0, 1.0];
    let xx = [0.0, 1.0, 1.0, 0.0];
    let yy = [0.0, 4.0, 4.0, 0.0];
    let opts = SinkhornOptions {
        reg: 0.3,
        tol: 1e-13,
        max_iter: 100000,
        ..Default::default()
    };
    fn objective(a: &[f64], b: &[f64], c: &[f64], opts: &SinkhornOptions) -> f64 {
        let r = sinkhorn(a, b, c, opts).unwrap();
        assert!(r.converged);
        let plan = r.plan(a, b, c, opts.reg).unwrap();
        plan.iter()
            .enumerate()
            .map(|(index, &p)| {
                if p == 0.0 {
                    0.0
                } else {
                    p * (c[index] + opts.reg * (p / (a[index / b.len()] * b[index % b.len()])).ln())
                }
            })
            .sum()
    }
    let primal = objective(&a, &b, &xy, &opts)
        - 0.5 * (objective(&a, &a, &xx, &opts) + objective(&b, &b, &yy, &opts));
    let dual = sinkhorn_divergence_dual(&a, &b, &xy, &xx, &yy, &opts).unwrap();
    assert!((dual - primal).abs() < 1e-10);
}
