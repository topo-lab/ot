//! Every public entry point must reject bad input with a typed error, never panic.

use topolab_ot::barycenter::{barycenter, BarycenterOptions};
use topolab_ot::cost::{pairwise, Metric};
use topolab_ot::emd::{emd, EmdOptions};
use topolab_ot::gromov::{entropic_gromov_wasserstein, EntropicGromovWassersteinOptions};
use topolab_ot::one_d::{sliced_wasserstein, wasserstein_1d};
use topolab_ot::sinkhorn::{
    sinkhorn, sinkhorn_divergence, symmetric_sinkhorn, Method, SinkhornOptions,
};
use topolab_ot::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use topolab_ot::OtError;

/// `InvalidParameter` of `name` with `value`, and the range its message states.
fn invalid(name: &'static str, value: f64) -> OtError {
    let valid = match name {
        "reg" => "positive and finite",
        "reg_m" => "positive (Infinity for balanced OT)",
        "p" | "order" => "finite and ≥ 1",
        "internal_p" => "≥ 1 or Infinity",
        "tol" => "finite and non-negative",
        "epsilon_scaling" => "in (0, 1)",
        "d" | "count" | "max_iter" => "at least 1",
        _ => panic!("no range for {name}"),
    };
    OtError::InvalidParameter { name, value, valid }
}

const C2: [f64; 4] = [0.0, 1.0, 1.0, 0.0];
const H: [f64; 2] = [0.5, 0.5];

#[test]
fn cost_validation() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            pairwise(&[value], &[0.0], 1, Metric::SqEuclidean),
            Err(OtError::InvalidEntry { what: "x", .. })
        ));
        assert!(matches!(
            pairwise(&[0.0], &[value], 1, Metric::SqEuclidean),
            Err(OtError::InvalidEntry { what: "y", .. })
        ));
        assert!(matches!(
            pairwise(&[0.0], &[1.0], 1, Metric::Minkowski(value)),
            Err(OtError::InvalidParameter { name: "p", .. })
        ));
    }
    assert_eq!(
        pairwise(&[1e200], &[0.0], 1, Metric::SqEuclidean)
            .unwrap_err()
            .to_string(),
        "a squared distance between points of x and y overflows: rescale the points"
    );
    assert_eq!(
        pairwise(&[1.0], &[1.0], 0, Metric::SqEuclidean).unwrap_err(),
        invalid("d", 0.0)
    );
    assert!(matches!(
        pairwise(&[1.0, 2.0, 3.0], &[1.0, 2.0], 2, Metric::SqEuclidean),
        Err(OtError::Shape { what: "x", .. })
    ));
    assert!(matches!(
        pairwise(&[1.0, 2.0], &[1.0], 2, Metric::SqEuclidean),
        Err(OtError::Shape { what: "y", .. })
    ));
    assert_eq!(
        pairwise(&[], &[1.0], 1, Metric::SqEuclidean).unwrap_err(),
        OtError::Empty("points")
    );
    assert_eq!(
        pairwise(&[1.0], &[], 1, Metric::SqEuclidean).unwrap_err(),
        OtError::Empty("points")
    );
    assert_eq!(
        pairwise(&[1.0], &[2.0], 1, Metric::Minkowski(0.5)).unwrap_err(),
        invalid("p", 0.5)
    );
    // the p-norm distance, not its p-th power: |(1,1) − (3,1)|_3 = 2
    assert_eq!(
        pairwise(&[1.0, 1.0], &[3.0, 1.0], 2, Metric::Minkowski(3.0)).unwrap(),
        vec![2.0]
    );
    assert_eq!(Metric::default(), Metric::SqEuclidean);
}

#[test]
fn sinkhorn_validation() {
    let bad_scaling = SinkhornOptions {
        epsilon_scaling: Some(1.5),
        ..Default::default()
    };
    assert_eq!(
        sinkhorn(&H, &H, &C2, &bad_scaling).unwrap_err(),
        invalid("epsilon_scaling", 1.5)
    );
    assert!(matches!(
        sinkhorn(
            &H,
            &H,
            &C2,
            &SinkhornOptions {
                reg: f64::NAN,
                ..Default::default()
            }
        ),
        Err(OtError::InvalidParameter { name: "reg", .. })
    ));
    assert!(matches!(
        sinkhorn(
            &H,
            &H,
            &C2,
            &SinkhornOptions {
                reg: f64::INFINITY,
                ..Default::default()
            }
        ),
        Err(OtError::InvalidParameter { name: "reg", .. })
    ));
    assert!(matches!(
        sinkhorn(&H, &H, &[1.0, 2.0, 3.0], &SinkhornOptions::default()),
        Err(OtError::Shape { what: "cost", .. })
    ));
    assert_eq!(
        sinkhorn(
            &H,
            &H,
            &[0.0, f64::INFINITY, 1.0, 0.0],
            &SinkhornOptions::default()
        )
        .unwrap_err(),
        OtError::InvalidCost
    );
    assert_eq!(
        sinkhorn(&[1.0, -1.0], &H, &C2, &SinkhornOptions::default()).unwrap_err(),
        OtError::InvalidWeights("a")
    );
    assert_eq!(
        sinkhorn(&H, &[1.0, f64::NAN], &C2, &SinkhornOptions::default()).unwrap_err(),
        OtError::InvalidWeights("b")
    );
    // symmetric
    assert_eq!(
        symmetric_sinkhorn(
            &H,
            &C2,
            &SinkhornOptions {
                reg: 0.0,
                ..Default::default()
            }
        )
        .unwrap_err(),
        invalid("reg", 0.0)
    );
    assert!(matches!(
        symmetric_sinkhorn(&H, &[1.0], &SinkhornOptions::default()),
        Err(OtError::Shape { .. })
    ));
    assert!(matches!(
        symmetric_sinkhorn(&[], &C2, &SinkhornOptions::default()),
        Err(OtError::Empty("a"))
    ));
    // divergence propagates
    assert!(sinkhorn_divergence(&H, &H, &C2, &C2, &[1.0], &SinkhornOptions::default()).is_err());
    assert!(sinkhorn_divergence(&H, &H, &C2, &[1.0], &C2, &SinkhornOptions::default()).is_err());
    assert!(sinkhorn_divergence(&H, &H, &[1.0], &C2, &C2, &SinkhornOptions::default()).is_err());
}

#[test]
fn sinkhorn_symmetric_and_unbalanced_without_scaling() {
    let opts = SinkhornOptions {
        reg: 0.3,
        epsilon_scaling: None,
        tol: 1e-12,
        ..Default::default()
    };
    let r = symmetric_sinkhorn(&H, &C2, &opts).unwrap();
    assert!(r.converged && r.marginal_error < 1e-10);
    let u = sinkhorn_unbalanced(
        &H,
        &H,
        &C2,
        &UnbalancedOptions {
            reg: 0.3,
            reg_m: 1.0,
            epsilon_scaling: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(u.converged);
}

#[test]
fn sinkhorn_dense_falls_back_to_log_when_kernel_underflows() {
    // Row underflow: all costs in row 0 are astronomically large relative to ε.
    let a = [0.5, 0.5];
    let c_row = [5000.0, 5000.0, 0.0, 1.0];
    let dense = SinkhornOptions {
        reg: 1.0,
        method: Method::SinkhornKnopp,
        epsilon_scaling: None,
        tol: 1e-12,
        ..Default::default()
    };
    let r = sinkhorn(&a, &a, &c_row, &dense).unwrap();
    let l = sinkhorn(
        &a,
        &a,
        &c_row,
        &SinkhornOptions {
            method: Method::SinkhornStabilized,
            ..dense.clone()
        },
    )
    .unwrap();
    assert!(
        (r.transport_cost - l.transport_cost).abs() < 1e-6,
        "{} vs {}",
        r.transport_cost,
        l.transport_cost
    );
    // Column underflow: column 1 unreachable at this ε while rows stay finite.
    let c_col = [0.0, 5000.0, 1.0, 5000.0];
    let r = sinkhorn(&a, &a, &c_col, &dense).unwrap();
    let l = sinkhorn(
        &a,
        &a,
        &c_col,
        &SinkhornOptions {
            method: Method::SinkhornStabilized,
            ..dense.clone()
        },
    )
    .unwrap();
    assert!((r.transport_cost - l.transport_cost).abs() < 1e-6);
    // With ε-scaling the fallback happens at the last level only; result must agree too.
    let r = sinkhorn(
        &a,
        &a,
        &c_col,
        &SinkhornOptions {
            epsilon_scaling: Some(0.5),
            ..dense
        },
    )
    .unwrap();
    assert!((r.transport_cost - l.transport_cost).abs() < 1e-6);
}

#[test]
fn sinkhorn_dense_reports_non_convergence_within_budget() {
    let a = [0.3, 0.7];
    let b = [0.6, 0.4];
    let c = [0.0, 1.0, 2.0, 0.3];
    let r = sinkhorn(
        &a,
        &b,
        &c,
        &SinkhornOptions {
            reg: 0.05,
            max_iter: 2,
            tol: 1e-14,
            method: Method::SinkhornKnopp,
            epsilon_scaling: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!r.converged && r.iterations == 2);
    let r = sinkhorn(
        &a,
        &b,
        &c,
        &SinkhornOptions {
            reg: 0.05,
            max_iter: 2,
            tol: 1e-14,
            method: Method::SinkhornStabilized,
            epsilon_scaling: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!r.converged && r.iterations == 2);
    // check_every larger than max_iter: converge flag comes from the final check
    let r = sinkhorn(
        &a,
        &b,
        &c,
        &SinkhornOptions {
            reg: 1.0,
            max_iter: 200,
            tol: 1e-9,
            check_every: 1000,
            epsilon_scaling: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged);
}

#[test]
fn emd_validation() {
    assert_eq!(
        emd(&[1.0], &[0.5], &[1.0], &EmdOptions::default()).unwrap_err(),
        OtError::MassMismatch {
            sum_a: 1.0,
            sum_b: 0.5
        }
    );
    assert!(matches!(
        emd(&H, &H, &[1.0], &EmdOptions::default()),
        Err(OtError::Shape { what: "cost", .. })
    ));
    assert_eq!(
        emd(&[0.0, 0.0], &H, &C2, &EmdOptions::default()).unwrap_err(),
        OtError::InvalidWeights("a")
    );
    assert_eq!(
        emd(&H, &[], &C2, &EmdOptions::default()).unwrap_err(),
        OtError::Empty("b")
    );
    // tiny mass mismatch inside the tolerance is rescaled, not rejected
    let r = emd(&H, &[0.5 + 1e-13, 0.5], &C2, &EmdOptions::default()).unwrap();
    assert!(r.cost.abs() < 1e-12);
}

#[test]
fn one_d_validation() {
    assert!(matches!(
        wasserstein_1d(&[1.0, 2.0], &[1.0], &[1.0], &[1.0], 2.0),
        Err(OtError::Shape { what: "x", .. })
    ));
    assert!(matches!(
        wasserstein_1d(&[1.0], &[1.0, 2.0], &[1.0], &[1.0], 2.0),
        Err(OtError::Shape { what: "y", .. })
    ));
    assert_eq!(
        wasserstein_1d(&[1.0], &[1.0], &[1.0], &[1.0], 0.5).unwrap_err(),
        invalid("p", 0.5)
    );
    assert_eq!(
        wasserstein_1d(&[f64::NAN], &[1.0], &[1.0], &[1.0], 2.0)
            .unwrap_err()
            .to_string(),
        "x[0] must be finite, got NaN"
    );
    assert_eq!(
        wasserstein_1d(&[1.0], &[1.0], &[0.0], &[1.0], 2.0).unwrap_err(),
        OtError::InvalidWeights("a")
    );
    assert_eq!(
        wasserstein_1d(&[1.0], &[1.0], &[1.0], &[-1.0], 2.0).unwrap_err(),
        OtError::InvalidWeights("b")
    );
    // zero-weight atoms are skipped, not counted
    let w = wasserstein_1d(&[0.0, 100.0], &[1.0], &[1.0, 0.0], &[1.0], 1.0).unwrap();
    assert!((w - 1.0).abs() < 1e-14);
    let w = wasserstein_1d(&[0.0], &[1.0, 100.0], &[1.0], &[1.0, 0.0], 1.0).unwrap();
    assert!((w - 1.0).abs() < 1e-14);
    // non-integer p uses powf
    let w = wasserstein_1d(&[0.0], &[2.0], &[1.0], &[1.0], 1.5).unwrap();
    assert!((w - 2f64.powf(1.5)).abs() < 1e-14);

    let p = [1.0, 0.0];
    assert_eq!(
        sliced_wasserstein(&[1.0], &[1.0], 0, &[1.0], &[1.0], &p, 2.0).unwrap_err(),
        invalid("d", 0.0)
    );
    assert!(matches!(
        sliced_wasserstein(&[1.0], &[1.0, 2.0], 2, &[1.0], &[1.0], &p, 2.0),
        Err(OtError::Shape { what: "x", .. })
    ));
    assert!(matches!(
        sliced_wasserstein(&[1.0, 2.0], &[1.0], 2, &[1.0], &[1.0], &p, 2.0),
        Err(OtError::Shape { what: "y", .. })
    ));
    assert!(matches!(
        sliced_wasserstein(&[1.0, 2.0], &[1.0, 2.0], 2, &[1.0], &[1.0], &[1.0], 2.0),
        Err(OtError::Shape {
            what: "projections",
            ..
        })
    ));
    assert!(matches!(
        sliced_wasserstein(&[1.0, 2.0], &[1.0, 2.0], 2, &[1.0], &[1.0], &[], 2.0),
        Err(OtError::Shape {
            what: "projections",
            ..
        })
    ));
    assert_eq!(
        sliced_wasserstein(&[1.0, 2.0], &[1.0, 2.0], 2, &[1.0], &[1.0], &p, 0.0).unwrap_err(),
        invalid("p", 0.0)
    );
    assert_eq!(
        sliced_wasserstein(&[1.0, 2.0], &[1.0, 2.0], 2, &[0.0], &[1.0], &p, 2.0).unwrap_err(),
        OtError::InvalidWeights("a")
    );
    assert_eq!(
        sliced_wasserstein(&[1.0, 2.0], &[1.0, 2.0], 2, &[1.0], &[0.0], &p, 2.0).unwrap_err(),
        OtError::InvalidWeights("b")
    );
    // one axis-aligned direction reduces to the 1-D distance along that axis
    let x = [0.0, 5.0, 1.0, 7.0];
    let y = [3.0, -2.0, 4.0, 9.0];
    let w = [0.5, 0.5];
    let s = sliced_wasserstein(&x, &y, 2, &w, &w, &p, 2.0).unwrap();
    let one = wasserstein_1d(&[0.0, 1.0], &[3.0, 4.0], &w, &w, 2.0).unwrap();
    assert!((s - one.sqrt()).abs() < 1e-12);
}

#[test]
fn unbalanced_validation() {
    assert_eq!(
        sinkhorn_unbalanced(
            &H,
            &H,
            &C2,
            &UnbalancedOptions {
                reg: 0.0,
                ..Default::default()
            }
        )
        .unwrap_err(),
        invalid("reg", 0.0)
    );
    assert_eq!(
        sinkhorn_unbalanced(
            &H,
            &H,
            &C2,
            &UnbalancedOptions {
                reg_m: -1.0,
                ..Default::default()
            }
        )
        .unwrap_err(),
        invalid("reg_m", -1.0)
    );
    assert_eq!(
        sinkhorn_unbalanced(
            &H,
            &H,
            &C2,
            &UnbalancedOptions {
                epsilon_scaling: Some(0.0),
                ..Default::default()
            }
        )
        .unwrap_err(),
        invalid("epsilon_scaling", 0.0)
    );
    assert!(matches!(
        sinkhorn_unbalanced(&H, &H, &[1.0], &UnbalancedOptions::default()),
        Err(OtError::Shape { .. })
    ));
    assert_eq!(
        sinkhorn_unbalanced(&[0.0], &H, &C2, &UnbalancedOptions::default()).unwrap_err(),
        OtError::InvalidWeights("a")
    );
    assert_eq!(
        sinkhorn_unbalanced(&H, &[f64::NAN, 1.0], &C2, &UnbalancedOptions::default()).unwrap_err(),
        OtError::InvalidWeights("b")
    );
    // hits max_iter without converging
    let r = sinkhorn_unbalanced(
        &[1.0, 2.0],
        &[0.5, 0.5],
        &[0.0, 1.0, 2.0, 0.1],
        &UnbalancedOptions {
            reg: 0.01,
            reg_m: 5.0,
            max_iter: 1,
            tol: 1e-15,
            epsilon_scaling: None,
            overrelaxation: true,
        },
    )
    .unwrap();
    assert!(!r.converged && r.iterations == 1);
    // plan materialisation
    let r = sinkhorn_unbalanced(
        &H,
        &H,
        &C2,
        &UnbalancedOptions {
            reg: 0.5,
            reg_m: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    let p = r.plan(&H, &H, &C2, 0.5).unwrap();
    let mass: f64 = p.iter().sum();
    assert!((mass - r.mass).abs() < 1e-12);
}

#[test]
fn barycenter_validation() {
    let c = C2;
    assert_eq!(
        barycenter(&H, 0, &c, &[1.0], &BarycenterOptions::default()).unwrap_err(),
        OtError::Empty("support")
    );
    assert!(matches!(
        barycenter(
            &[1.0, 2.0, 3.0],
            2,
            &c,
            &[1.0],
            &BarycenterOptions::default()
        ),
        Err(OtError::Shape { what: "hists", .. })
    ));
    assert!(matches!(
        barycenter(&[], 2, &c, &[1.0], &BarycenterOptions::default()),
        Err(OtError::Shape { what: "hists", .. })
    ));
    assert!(matches!(
        barycenter(&H, 2, &c, &[1.0, 1.0], &BarycenterOptions::default()),
        Err(OtError::Shape {
            what: "weights",
            ..
        })
    ));
    assert_eq!(
        barycenter(&H, 2, &c, &[0.0], &BarycenterOptions::default()).unwrap_err(),
        OtError::InvalidWeights("weights")
    );
    assert!(matches!(
        barycenter(&H, 2, &[1.0], &[1.0], &BarycenterOptions::default()),
        Err(OtError::Shape { what: "cost", .. })
    ));
    assert_eq!(
        barycenter(
            &H,
            2,
            &c,
            &[1.0],
            &BarycenterOptions {
                reg: -1.0,
                ..Default::default()
            }
        )
        .unwrap_err(),
        invalid("reg", -1.0)
    );
    assert_eq!(
        barycenter(&[0.0, 0.0], 2, &c, &[1.0], &BarycenterOptions::default()).unwrap_err(),
        OtError::InvalidWeights("hists")
    );
    // A zero iteration budget never produces an iterate: the old code returned
    // an all-NaN histogram. It is a parameter error, like a non-positive reg.
    assert_eq!(
        barycenter(
            &H,
            2,
            &c,
            &[1.0],
            &BarycenterOptions {
                max_iter: 0,
                ..Default::default()
            }
        )
        .unwrap_err(),
        invalid("max_iter", 0.0)
    );
    // max_iter hit
    let r = barycenter(
        &[1.0, 0.0, 0.0, 1.0],
        2,
        &c,
        &[0.5, 0.5],
        &BarycenterOptions {
            reg: 0.1,
            max_iter: 1,
            tol: 1e-15,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!r.converged && r.iterations == 1);
}

#[test]
fn gromov_validation() {
    let d = C2;
    assert_eq!(
        entropic_gromov_wasserstein(
            &d,
            &H,
            &d,
            &H,
            &EntropicGromovWassersteinOptions {
                reg: 0.0,
                ..Default::default()
            }
        )
        .unwrap_err(),
        invalid("reg", 0.0)
    );
    assert!(matches!(
        entropic_gromov_wasserstein(
            &[1.0],
            &H,
            &d,
            &H,
            &EntropicGromovWassersteinOptions::default()
        ),
        Err(OtError::Shape { .. })
    ));
    assert!(matches!(
        entropic_gromov_wasserstein(
            &d,
            &H,
            &[1.0],
            &H,
            &EntropicGromovWassersteinOptions::default()
        ),
        Err(OtError::Shape { .. })
    ));
    assert_eq!(
        entropic_gromov_wasserstein(
            &d,
            &[1.0, 0.0],
            &d,
            &[0.3, 0.3],
            &EntropicGromovWassersteinOptions::default()
        )
        .unwrap_err(),
        OtError::MassMismatch {
            sum_a: 1.0,
            sum_b: 0.6
        }
    );
    assert_eq!(
        entropic_gromov_wasserstein(
            &d,
            &[0.0, 0.0],
            &d,
            &H,
            &EntropicGromovWassersteinOptions::default()
        )
        .unwrap_err(),
        OtError::InvalidWeights("p")
    );
    assert_eq!(
        entropic_gromov_wasserstein(
            &d,
            &H,
            &d,
            &[-1.0, 2.0],
            &EntropicGromovWassersteinOptions::default()
        )
        .unwrap_err(),
        OtError::InvalidWeights("q")
    );
    // max_iter hit: not converged
    let d1 = [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0];
    let d2 = [0.0, 2.0, 1.0, 2.0, 0.0, 1.5, 1.0, 1.5, 0.0];
    let w = [1.0 / 3.0; 3];
    let r = entropic_gromov_wasserstein(
        &d1,
        &w,
        &d2,
        &w,
        &EntropicGromovWassersteinOptions {
            reg: 0.05,
            max_iter: 1,
            tol: 1e-15,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!r.converged && r.iterations == 1);
}

#[test]
fn persistence_validation() {
    use topolab_ot::persistence::{bottleneck, wasserstein};
    let inf = f64::INFINITY;
    let x = [0.0, 1.0, 0.5, 2.0];
    // shapes
    assert!(matches!(
        wasserstein(&[0.0, 1.0, 2.0], &x, 1.0, 2.0),
        Err(OtError::Shape { what: "dgm1", .. })
    ));
    assert!(matches!(
        bottleneck(&x, &[1.0]),
        Err(OtError::Shape { what: "dgm2", .. })
    ));
    // invalid points: NaN, death < birth, birth = +inf, death = -inf
    for bad in [
        [f64::NAN, 1.0],
        [0.0, f64::NAN],
        [2.0, 1.0],
        [inf, inf],
        [-inf, -inf],
        [1.0, -inf],
    ] {
        assert_eq!(
            wasserstein(&bad, &x, 1.0, 2.0).unwrap_err(),
            OtError::InvalidDiagram("dgm1")
        );
        assert_eq!(
            bottleneck(&x, &bad).unwrap_err(),
            OtError::InvalidDiagram("dgm2")
        );
    }
    // parameters: order ≥ 1 and finite, internal_p ≥ 1 (∞ allowed)
    for q in [0.5, f64::NAN, inf, -1.0] {
        assert!(matches!(
            wasserstein(&x, &x, q, 2.0),
            Err(OtError::InvalidParameter { name: "order", .. })
        ));
    }
    for p in [0.9, f64::NAN, -inf] {
        assert!(matches!(
            wasserstein(&x, &x, 1.0, p),
            Err(OtError::InvalidParameter {
                name: "internal_p",
                ..
            })
        ));
    }
    // a point's distance to the diagonal overflowing at this order: refused
    // (an infinite cost would stop the simplex at its starting basis)
    let overflow = |r: Result<_, OtError>| matches!(r, Err(OtError::Unrepresentable(m)) if m.contains(" overflows: scale the diagrams down"));
    let (far1, far2) = ([0.0, 1e104], [0.0, 1e104 + 1e90]);
    assert!(overflow(wasserstein(&far1, &far2, 3.0, inf)));
    assert!(wasserstein(&far1, &far2, 1.0, inf)
        .unwrap()
        .distance
        .is_finite());
    assert!(overflow(wasserstein(&far1, &[], 3.0, inf)));
    // the same for a gap between matched essential points
    assert!(overflow(wasserstein(&[0.0, inf], &[1e104, inf], 3.0, inf)));
    // each power finite, their sum not: refused
    assert!(overflow(wasserstein(
        &[0.0, 2.4e154, 0.0, 2.4e154],
        &[],
        2.0,
        inf
    )));
    // the distance itself overflows (2e308 to the diagonal in L1): order 1 cannot be lowered
    assert_eq!(
        wasserstein(&[-1e308, 1e308], &[], 1.0, 1.0).unwrap_err(),
        OtError::Unrepresentable("a distance overflows: scale the diagrams down")
    );
    // matched essential points 2e308 apart: a finite bottleneck distance that
    // overflows, refused like W_1's, not the +∞ of unmatched essential parts
    for (d, e) in [
        ([-1e308, inf], [1e308, inf]),
        ([-inf, -1e308], [-inf, 1e308]),
    ] {
        assert_eq!(
            bottleneck(&d, &e).unwrap_err(),
            OtError::Unrepresentable("a distance overflows: scale the diagrams down")
        );
        assert_eq!(
            wasserstein(&d, &e, 1.0, inf).unwrap_err(),
            OtError::Unrepresentable("a distance overflows: scale the diagrams down")
        );
    }
    let unmatched = bottleneck(&[0.0, inf], &[]).unwrap();
    assert!(unmatched.distance == inf && unmatched.matching.is_empty());
    // finite points never overflow: the diagonal distance is halved first
    assert_eq!(
        bottleneck(&[-1.7e308, 1.7e308], &[1.7e308, 1.7e308])
            .unwrap()
            .distance,
        1.7e308
    );
    // powers that underflow while the diagrams differ: refused, not 0
    // (the distances are 0.005 and 5e-201)
    let underflow = OtError::Unrepresentable(
        "the distances to the power order underflow: scale the diagrams up or lower order",
    );
    assert_eq!(
        wasserstein(&[0.0, 0.01], &[], 200.0, inf).unwrap_err(),
        underflow
    );
    assert_eq!(
        wasserstein(&[0.0, 1e-200], &[], 2.0, inf).unwrap_err(),
        underflow
    );
    assert_eq!(
        wasserstein(&[0.0, 1.0], &[1e-170, 1.0], 2.0, inf).unwrap_err(),
        underflow
    );
    // order 1 has no power: the same inputs give their distances
    assert_eq!(
        wasserstein(&[0.0, 1e-200], &[], 1.0, inf).unwrap().distance,
        5e-201
    );
    assert_eq!(
        wasserstein(&[0.0, 1.0], &[1e-170, 1.0], 1.0, inf)
            .unwrap()
            .distance,
        1e-170
    );
    // a sum of zero from equal diagrams, or from points on the diagonal, is 0 at every order
    assert_eq!(
        wasserstein(&[0.0, 1e-200], &[0.0, 1e-200], 2.0, inf)
            .unwrap()
            .distance,
        0.0
    );
    assert_eq!(
        wasserstein(&[1.0, 1.0], &[], 200.0, inf).unwrap().distance,
        0.0
    );
    // a sum just above the floor is returned
    let above = wasserstein(&[0.0, 1e-141], &[], 2.0, inf).unwrap().distance;
    assert!((above / 5e-142 - 1.0).abs() < 1e-15);
    assert!(topolab_ot::persistence::POWER_SUM_FLOOR == 2f64.powi(-940));
    // L_2 and L_p ground distances whose squares (powers) overflow or underflow:
    // computed from scaled gaps, so the direct match is not lost to the diagonal
    let close = |x: f64, y: f64| (x / y - 1.0).abs() < 1e-15;
    let small = wasserstein(&[0.0, 2.0], &[1.0, 3.0], 1.0, 2.0).unwrap();
    assert!(close(small.distance, 2f64.sqrt()));
    let big = wasserstein(&[0.0, 2e200], &[1e200, 3e200], 1.0, 2.0).unwrap();
    assert!(close(big.distance, 2f64.sqrt() * 1e200), "{}", big.distance);
    assert_eq!(big.matching, small.matching);
    let tiny = wasserstein(&[0.0, 2e-170], &[1e-170, 3e-170], 1.0, 2.0).unwrap();
    assert!(
        close(tiny.distance, 2f64.sqrt() * 1e-170),
        "{}",
        tiny.distance
    );
    let cube = wasserstein(&[0.0, 2e200], &[1e200, 3e200], 1.0, 3.0).unwrap();
    assert!(
        close(cube.distance, 2f64.cbrt() * 1e200),
        "{}",
        cube.distance
    );
    let cube_tiny = wasserstein(&[0.0, 2e-120], &[1e-120, 3e-120], 1.0, 3.0).unwrap();
    assert!(
        close(cube_tiny.distance, 2f64.cbrt() * 1e-120),
        "{}",
        cube_tiny.distance
    );
    // a death − birth that overflows: its distance to the diagonal is scaled first
    assert_eq!(
        wasserstein(&[-1e308, 1e308], &[], 1.0, inf)
            .unwrap()
            .distance,
        1e308
    );
    assert!(close(
        wasserstein(&[-1e308, 1e308], &[], 1.0, 2.0)
            .unwrap()
            .distance,
        2f64.sqrt() * 1e308
    ));
    // bottleneck: a point whose death − birth overflows is at half that distance from the diagonal
    assert_eq!(bottleneck(&[-1e308, 1e308], &[]).unwrap().distance, 1e308);
    assert_eq!(bottleneck(&[0.0, 2.0], &[]).unwrap().distance, 1.0);
    // empty diagrams, and essential parts that cannot be matched
    assert_eq!(wasserstein(&[], &[], 2.0, inf).unwrap().distance, 0.0);
    assert_eq!(bottleneck(&[], &[]).unwrap().distance, 0.0);
    let w = wasserstein(&[0.0, inf], &[], 1.0, inf).unwrap();
    assert!(w.distance.is_infinite() && w.matching.is_empty());
    let b = bottleneck(&[-inf, inf], &[0.0, inf]).unwrap();
    assert!(b.distance.is_infinite() && b.matching.is_empty());
}
