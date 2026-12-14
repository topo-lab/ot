//! `sinkhorn::sinkhorn_plan` and `sinkhorn::sinkhorn_divergence_detailed`:
//! the functions npm's `sinkhornPlan` and `sinkhornDivergence` (and Python's
//! `sinkhorn_plan` and `sinkhorn_divergence`) compute, with the checks and
//! the status the packages report.

use topolab_ot::sinkhorn::{
    plan_from_potentials, sinkhorn, sinkhorn_divergence, sinkhorn_divergence_detailed,
    sinkhorn_divergence_dual, sinkhorn_plan, symmetric_sinkhorn, DivergenceError, DivergenceTerm,
    SinkhornOptions,
};
use topolab_ot::OtError;

const H: [f64; 2] = [0.5, 0.5];
const C2: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `a`, `b`, `c_xy`, `c_xx`, `c_yy`.
type Problem = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Three weights on a line against two, with their costs.
fn problem() -> Problem {
    let x = [0.0, 0.3, 1.1];
    let y = [0.2, 0.9];
    let sq = |p: &[f64], q: &[f64]| -> Vec<f64> {
        p.iter()
            .flat_map(|&s| q.iter().map(move |&t| (s - t) * (s - t)))
            .collect()
    };
    (
        vec![0.2, 0.5, 0.3],
        vec![0.6, 0.4],
        sq(&x, &y),
        sq(&x, &x),
        sq(&y, &y),
    )
}

#[test]
fn the_checked_plan_has_the_bits_of_the_unchecked_one() {
    let (a, b, c, _, _) = problem();
    let opts = SinkhornOptions {
        reg: 0.05,
        ..SinkhornOptions::default()
    };
    let r = sinkhorn(&a, &b, &c, &opts).unwrap();
    let checked = sinkhorn_plan(&a, &b, &c, &r.f, &r.g, opts.reg).unwrap();
    let plain = plan_from_potentials(&a, &b, &c, &r.f, &r.g, opts.reg).unwrap();
    assert_eq!(bits(&checked), bits(&plain));
    assert_eq!(bits(&checked), bits(&r.plan(&a, &b, &c, opts.reg).unwrap()));
}

#[test]
fn the_checked_plan_refuses_in_order() {
    let (f, g) = ([0.1, -0.1], [0.0, 0.2]);
    let shape = |expected, got, what| OtError::Shape {
        expected,
        got,
        what,
    };
    // shapes first (f, g, then the cost), even with an invalid reg
    assert_eq!(
        sinkhorn_plan(&H, &H, &[0.0], &[0.0], &[0.0], 0.0),
        Err(shape(2, 1, "f"))
    );
    assert_eq!(
        sinkhorn_plan(&H, &H, &[0.0], &f, &[0.0], 0.0),
        Err(shape(2, 1, "g"))
    );
    assert_eq!(
        sinkhorn_plan(&H, &H, &[0.0], &f, &g, 0.0),
        Err(shape(4, 1, "cost"))
    );
    // then reg (an infinite one too), then the weights
    for reg in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            sinkhorn_plan(&[f64::NAN, 0.5], &H, &C2, &f, &g, reg),
            Err(OtError::InvalidParameter { name: "reg", .. })
        ));
    }
    for (a, b, what) in [
        ([f64::NAN, 0.5], H, "a"),
        ([0.5, -0.5], H, "a"),
        (H, [0.5, f64::INFINITY], "b"),
    ] {
        assert_eq!(
            sinkhorn_plan(&a, &b, &C2, &f, &g, 0.5),
            Err(OtError::InvalidWeights(what))
        );
    }
    // weights summing to zero are a plan of zeros, not an error
    assert_eq!(
        sinkhorn_plan(&[0.0, 0.0], &H, &C2, &f, &g, 0.5).unwrap(),
        [0.0; 4]
    );
}

#[test]
fn a_plan_entry_that_is_not_finite_is_refused_with_its_cause() {
    let overflow = OtError::Unrepresentable(
        "a plan entry a_i b_j exp((f_i + g_j − M_ij) / reg) overflows: \
         f and g are too large for this M and reg (pass the potentials of a solve of this problem)",
    );
    for (f, reg) in [([1e300, 0.0], 0.1), ([800.0, 0.0], 1.0)] {
        assert_eq!(
            sinkhorn_plan(&H, &H, &C2, &f, &[0.0, 0.0], reg),
            Err(overflow.clone())
        );
    }
    // (NaN is not equal to itself: matched, not compared)
    match sinkhorn_plan(&H, &H, &C2, &[0.0, f64::NAN], &[0.0, 0.0], 0.5) {
        Err(OtError::InvalidEntry {
            what: "f",
            index: 1,
            value,
            valid: "finite",
        }) => assert!(value.is_nan()),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        sinkhorn_plan(&H, &H, &C2, &[0.0, 0.0], &[f64::INFINITY, 0.0], 0.5),
        Err(OtError::InvalidEntry {
            what: "g",
            index: 0,
            value: f64::INFINITY,
            valid: "finite",
        })
    );
    assert_eq!(
        sinkhorn_plan(
            &H,
            &H,
            &[0.0, f64::NAN, 1.0, 0.0],
            &[0.0; 2],
            &[0.0; 2],
            0.5
        ),
        Err(OtError::InvalidCost)
    );
    // an entry that is zero is not refused: a zero weight, or C_ij = +∞
    assert_eq!(
        sinkhorn_plan(&[0.0, 1.0], &H, &C2, &[800.0, 0.0], &[0.0, 0.0], 1.0).unwrap()[..2],
        [0.0, 0.0]
    );
    assert_eq!(
        sinkhorn_plan(
            &H,
            &H,
            &[0.0, f64::INFINITY, 1.0, 0.0],
            &[0.0; 2],
            &[0.0; 2],
            0.5
        )
        .unwrap()[1],
        0.0
    );
}

#[test]
fn the_detailed_divergence_has_the_bits_of_the_divergence_and_the_status_of_its_solves() {
    let (a, b, c_xy, c_xx, c_yy) = problem();
    for (reg, max_iter) in [(0.05, 10_000), (0.01, 10_000), (0.05, 3), (0.5, 0)] {
        let opts = SinkhornOptions {
            reg,
            max_iter,
            ..SinkhornOptions::default()
        };
        let r = sinkhorn_divergence_detailed(&a, &b, &c_xy, &c_xx, &c_yy, &opts).unwrap();
        let (s, xy, xx, yy) = sinkhorn_divergence(&a, &b, &c_xy, &c_xx, &c_yy, &opts).unwrap();
        assert_eq!(
            bits(&[r.divergence, r.cost_xy, r.cost_xx, r.cost_yy]),
            bits(&[s, xy, xx, yy])
        );
        let solves = [
            sinkhorn(&a, &b, &c_xy, &opts).unwrap(),
            symmetric_sinkhorn(&a, &c_xx, &opts).unwrap(),
            symmetric_sinkhorn(&b, &c_yy, &opts).unwrap(),
        ];
        assert_eq!(r.converged, solves.iter().all(|s| s.converged));
        assert_eq!(
            r.iterations,
            solves.iter().map(|s| s.iterations).sum::<usize>()
        );
        let largest = solves.iter().map(|s| s.marginal_error).fold(0.0, f64::max);
        assert_eq!(r.marginal_error.to_bits(), largest.to_bits());
        if r.converged {
            assert!(r.marginal_error <= opts.tol);
        }
    }
}

#[test]
fn a_nan_residual_is_the_largest_and_the_divergence_does_not_converge() {
    // weights near f64::MAX overflow the plan's row sums: ∞ − ∞ = NaN
    let big = [f64::MAX / 2.0, f64::MAX / 2.0];
    let opts = SinkhornOptions {
        reg: 0.5,
        max_iter: 50,
        epsilon_scaling: None,
        ..SinkhornOptions::default()
    };
    let r = sinkhorn_divergence_detailed(&big, &big, &C2, &C2, &C2, &opts).unwrap();
    assert!(r.marginal_error.is_nan(), "{r:?}");
    assert!(!r.converged);
}

#[test]
fn an_error_names_the_solve_it_comes_from() {
    let opts = SinkhornOptions {
        reg: 0.5,
        ..SinkhornOptions::default()
    };
    let one = [1.0];
    let shape = OtError::Shape {
        expected: 4,
        got: 1,
        what: "cost",
    };
    for (xy, xx, yy, term) in [
        (&one[..], &C2[..], &C2[..], DivergenceTerm::Xy),
        (&C2[..], &one[..], &C2[..], DivergenceTerm::Xx),
        (&C2[..], &C2[..], &one[..], DivergenceTerm::Yy),
    ] {
        let e = sinkhorn_divergence_detailed(&H, &H, xy, xx, yy, &opts).unwrap_err();
        assert_eq!(
            e,
            DivergenceError {
                term,
                error: shape.clone()
            }
        );
        assert_eq!(
            e.to_string(),
            format!(
                "the solve with {}: cost: expected length 4, got 1",
                term.cost()
            )
        );
        assert_eq!(
            std::error::Error::source(&e).map(|s| s.to_string()),
            Some(shape.to_string())
        );
        assert_eq!(
            sinkhorn_divergence_dual(&H, &H, xy, xx, yy, &opts),
            Err(shape.clone())
        );
        // `?` into an OtError keeps the error alone, as sinkhorn_divergence returns it
        assert_eq!(OtError::from(e), shape);
        assert_eq!(
            sinkhorn_divergence(&H, &H, xy, xx, yy, &opts).unwrap_err(),
            shape
        );
    }
    let bad = SinkhornOptions { reg: 0.0, ..opts };
    assert!(matches!(
        sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, &bad),
        Err(DivergenceError {
            term: DivergenceTerm::Xy,
            error: OtError::InvalidParameter { name: "reg", .. }
        })
    ));
}

#[test]
fn unequal_mass_is_rejected_before_the_cost_matrix() {
    let opts = SinkhornOptions::default();
    let e = sinkhorn(&H, &[2.], &[], &opts).unwrap_err();
    assert_eq!(
        e,
        OtError::MassMismatch {
            sum_a: 1.,
            sum_b: 2.
        }
    );
}
