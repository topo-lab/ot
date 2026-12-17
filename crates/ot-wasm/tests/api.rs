//! Native tests of the binding logic (`ot_wasm::api`): every function, every
//! option code, every error path, and the names errors carry to JavaScript.

use ot_core::cost::Metric;
use ot_core::OtError;
use ot_wasm::api::*;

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

const H: [f64; 2] = [0.5, 0.5];
const C2: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

/// The message JavaScript would see, numbers spelled the Rust way.
fn msg(f: Failure) -> String {
    f.message_with(|v| v.to_string())
}

#[test]
fn failures_carry_the_typescript_names_and_their_kind() {
    let f = |error, names| Failure { error, names };
    // every variant that names a parameter, renamed by the export's table
    let shape = OtError::Shape {
        expected: 4,
        got: 3,
        what: "cost",
    };
    assert_eq!(
        msg(f(shape.clone(), TRANSPORT)),
        "M: expected length 4, got 3"
    );
    assert_eq!(
        msg(f(shape, SAME)),
        "cost: expected length 4, got 3",
        "no table entry: the engine's name"
    );
    assert_eq!(msg(f(OtError::Empty("dgm1"), DIAGRAMS)), "D is empty");
    assert_eq!(
        msg(f(OtError::InvalidWeights("p"), GROMOV)),
        "a: weights must be finite and non-negative"
    );
    assert_eq!(
        msg(f(invalid("reg_m", 0.0), UNBALANCED)),
        "regM must be positive (Infinity for balanced OT), got 0"
    );
    assert_eq!(
        msg(f(OtError::InvalidDiagram("dgm2"), DIAGRAMS)),
        "E: diagram points need birth <= death, no NaN, birth < +inf and death > -inf"
    );
    // the common names apply after the export's own
    assert_eq!(
        msg(f(invalid("max_iter", 0.0), TRANSPORT)),
        "maxIter must be at least 1, got 0"
    );
    assert_eq!(
        f(OtError::IterationLimit, SAME).public("epsilon_scaling"),
        "epsilonScaling"
    );
    // a non-finite cost matrix is named when the export has one
    assert_eq!(
        msg(f(OtError::InvalidCost, DIVERGENCE_XX)),
        "MXX: cost matrix must be finite"
    );
    assert_eq!(
        msg(f(OtError::InvalidCost, SAME)),
        "cost matrix must be finite"
    );
    assert_eq!(
        msg(f(
            OtError::MassMismatch {
                sum_a: 1.0,
                sum_b: 2.0
            },
            TRANSPORT
        )),
        "balanced OT needs equal mass: sum(a)=1, sum(b)=2"
    );
    // RangeError for arguments, Error for failures inside the engine
    assert!(f(OtError::InvalidCost, SAME).is_argument());
    assert!(!f(OtError::IterationLimit, SAME).is_argument());
    // numbers are spelled by the caller
    assert_eq!(
        f(invalid("reg", f64::INFINITY), TRANSPORT).message_with(|_| "Infinity".into()),
        "reg must be positive and finite, got Infinity"
    );
}

#[test]
fn metric_codes() {
    assert_eq!(metric_from(0, 2.0), Metric::SqEuclidean);
    assert_eq!(metric_from(1, 2.0), Metric::Euclidean);
    assert_eq!(metric_from(2, 3.0), Metric::Minkowski(3.0));
    // the p-norm distance: |(0,0) − (3,4)|_1 = 7
    assert_eq!(
        pairwise_cost(&[0.0, 0.0], &[3.0, 4.0], 2, 2, 1.0).unwrap(),
        vec![7.0]
    );
    assert_eq!(metric_from(99, 2.0), Metric::SqEuclidean);
    assert_eq!(
        pairwise_cost(&[0.0, 0.0], &[3.0, 4.0], 2, 1, 2.0).unwrap(),
        vec![5.0]
    );
    assert_eq!(
        pairwise_cost(&[0.0], &[1.0], 0, 0, 2.0).unwrap_err().error,
        invalid("d", 0.0)
    );
}

#[test]
fn sinkhorn_paths() {
    // log + scaling
    let r = sinkhorn_solve(&H, &H, &C2, 0.5, 1000, 1e-12, 0.5, 0).unwrap();
    // [cost, dual_value, marginal_error, iterations, converged, f, g]
    assert_eq!(r.len(), 5 + 2 + 2);
    assert_eq!(r[4], 1.0);
    assert!(r[3] >= 1.0 && r[3].fract() == 0.0);
    assert!(r[2] <= 1e-12 && (r[0] - r[1]).abs() < 0.5);
    let (f, g) = (&r[5..7], &r[7..9]);
    // dense, no scaling
    let d = sinkhorn_solve(&H, &H, &C2, 0.5, 1000, 1e-12, 0.0, 1).unwrap();
    assert!((r[0] - d[0]).abs() < 1e-9);
    // not converged within one sweep
    assert_eq!(
        sinkhorn_solve(&[0.3, 0.7], &H, &C2, 0.01, 1, 1e-15, 0.0, 2).unwrap()[4],
        0.0
    );
    // errors name the TypeScript parameter
    let e = sinkhorn_solve(&H, &H, &C2, 0.0, 10, 1e-9, 0.5, 0).unwrap_err();
    assert_eq!(e.error, invalid("reg", 0.0));
    assert!(e.is_argument());
    assert_eq!(
        msg(sinkhorn_solve(&H, &H, &[0.0], 0.5, 10, 1e-9, 0.5, 0).unwrap_err()),
        "M: expected length 4, got 1"
    );
    // plan
    let p = sinkhorn_plan(&H, &H, &C2, f, g, 0.5).unwrap();
    let mass: f64 = p.iter().sum();
    assert!((mass - 1.0).abs() < 1e-9);
    assert_eq!(
        msg(sinkhorn_plan(&H, &H, &C2, &[0.0], g, 0.5).unwrap_err()),
        "f: expected length 2, got 1"
    );
    assert_eq!(
        msg(sinkhorn_plan(&H, &H, &C2, f, &[0.0], 0.5).unwrap_err()),
        "g: expected length 2, got 1"
    );
    assert_eq!(
        msg(sinkhorn_plan(&H, &H, &[0.0], f, g, 0.5).unwrap_err()),
        "M: expected length 4, got 1"
    );
    assert_eq!(
        msg(sinkhorn_plan(&H, &H, &C2, f, g, 0.0).unwrap_err()),
        "reg must be positive and finite, got 0"
    );
    // an infinite reg is refused as by the solvers, not read as a product plan
    assert_eq!(
        msg(sinkhorn_plan(&H, &H, &C2, f, g, f64::INFINITY).unwrap_err()),
        "reg must be positive and finite, got inf"
    );
    // finite potentials whose plan overflows are refused, not returned as ∞
    for (f, reg) in [([1e300, 0.0], 0.1), ([800.0, 0.0], 1.0)] {
        assert_eq!(
            msg(sinkhorn_plan(&H, &H, &C2, &f, &[0.0, 0.0], reg).unwrap_err()),
            "a plan entry a_i b_j exp((f_i + g_j − M_ij) / reg) overflows: f and g are too large \
             for this M and reg (pass the potentials of a solve of this problem)"
        );
    }
    assert_eq!(
        msg(sinkhorn_plan(&[f64::NAN, 0.5], &H, &C2, f, g, 0.5).unwrap_err()),
        "a: weights must be finite and non-negative"
    );
    // an overflowing exponent against a zero weight is an exact 0
    assert_eq!(
        sinkhorn_plan(&[0.0, 1.0], &H, &C2, &[800.0, 0.0], &[0.0, 0.0], 1.0).unwrap()[..2],
        [0.0, 0.0]
    );
}

#[test]
fn divergence_diagnostics_and_the_matrix_each_error_names() {
    let d = sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, 0.5, 1000, 1e-12, 0.5).unwrap();
    assert_eq!(d.len(), 7);
    assert!(d[0].abs() < 1e-8);
    assert_eq!(d[4], 1.0);
    assert!(d[5] <= 1e-12 && d[6] > 0.0);
    let starved = sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, 0.5, 0, 1e-12, 0.0).unwrap();
    assert_eq!(starved[4], 0.0);
    assert_eq!(starved[6], 0.0);
    assert!(sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, 0.0, 10, 1e-12, 0.0).is_err());
    // A NaN residual of one solve is the reported maximum, so `converged`
    // stays exactly `marginal_error <= tol`. Here weights near f64::MAX
    // overflow the plan's row sums, so the residuals are ∞ − ∞ = NaN.
    let big = [f64::MAX / 2.0, f64::MAX / 2.0];
    let nan = sinkhorn_divergence_detailed(&big, &big, &C2, &C2, &C2, 0.5, 50, 1e-9, 0.0).unwrap();
    assert_eq!(nan[4], 0.0);
    assert!(nan[5].is_nan(), "{nan:?}");
    // A zero-weight point far from the others at small ε made the
    // self-solve's residual NaN; it is finite now and the self-solve converges.
    let a = [0.5, 0.0, 0.5];
    let c_xx = [0.0, 1.0, 0.01, 1.0, 0.0, 0.81, 0.01, 0.81, 0.0];
    let d =
        sinkhorn_divergence_detailed(&a, &a, &c_xx, &c_xx, &c_xx, 0.001, 50, 1e-9, 0.0).unwrap();
    assert!(
        d[1].is_finite() && d[0] == 0.0 && d[4] == 1.0 && d[5] <= 1e-9,
        "{d:?}"
    );
    let one = [1.0];
    for (xy, xx, yy, name) in [
        (&one[..], &C2[..], &C2[..], "MXY"),
        (&C2[..], &one[..], &C2[..], "MXX"),
        (&C2[..], &C2[..], &one[..], "MYY"),
    ] {
        let e = sinkhorn_divergence_detailed(&H, &H, xy, xx, yy, 0.5, 10, 1e-12, 0.0).unwrap_err();
        assert_eq!(msg(e), format!("{name}: expected length 4, got 1"));
    }
    // the solve of b with itself calls its one weight vector `a` in ot-core
    assert_eq!(
        DIVERGENCE_YY.iter().find(|p| p.0 == "a").map(|p| p.1),
        Some("b")
    );
}

/// Writes `a`, `b`, `M` into a scratch and runs it; the output slice.
fn emd_in(
    s: &mut EmdScratch,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    max_pivots: usize,
) -> (i32, Vec<f64>) {
    let (n, m) = (a.len(), b.len());
    s.reserve(n + m + c.len() + 3 * (n + m) + 1);
    let buf = s.buffer();
    buf[..n].copy_from_slice(a);
    buf[n..n + m].copy_from_slice(b);
    buf[n + m..n + m + c.len()].copy_from_slice(c);
    let k = s.run(n, m, c.len(), max_pivots);
    (k, s.buffer()[n + m + c.len()..].to_vec())
}

#[test]
fn emd_scratch_paths() {
    // [cost, pivots, k, support (k), mass (k), u (n), v (m)] after the inputs
    let mut s = EmdScratch::new();
    assert_eq!(s.error(), "");
    let c = [1.0, 3.0, 2.0, 1.0];
    let (k, r) = emd_in(&mut s, &[0.4, 0.6], &H, &c, 0);
    assert_eq!(k, 3);
    assert!((r[0] - 1.1).abs() < 1e-12);
    assert_eq!(r[1], 0.0); // the greedy start is the optimum here
    assert_eq!(&r[2..6], &[3.0, 0.0, 2.0, 3.0]); // P = [[0.4, 0], [0.1, 0.5]]
    for (m, want) in r[6..9].iter().zip([0.4, 0.1, 0.5]) {
        assert!((m - want).abs() < 1e-15); // masses on the 2⁻ᴷ grid
    }
    let plan = vec![r[6], 0.0, r[7], r[8]];
    let res = ot_core::emd::EmdResult {
        plan,
        cost: r[0],
        u: r[9..11].to_vec(),
        v: r[11..13].to_vec(),
        pivots: 0,
    };
    assert_eq!(
        ot_core::certificate::verify(&[0.4, 0.6], &H, &c, &res, 1e-12),
        Ok(())
    );
    // equal masses on a square problem: the assignment path, no pivots
    let (k, r) = emd_in(&mut s, &H, &H, &C2, 0);
    assert_eq!((k, &r[..7]), (2, &[0.0, 0.0, 2.0, 0.0, 3.0, 0.5, 0.5][..]));
    // unequal masses: the simplex
    let (w4, c44) = (
        [0.1, 0.2, 0.3, 0.4],
        (0..16).map(|e| ((e * 7) % 11) as f64).collect::<Vec<_>>(),
    );
    assert!(emd_in(&mut s, &w4, &w4, &c44, 0).1[1] > 1.0);
    // an argument out of range: -1 (RangeError) and a message in the API's names
    assert_eq!(emd_in(&mut s, &[1.0], &[2.0], &[1.0], 0).0, -1);
    assert!(s.error().contains("equal mass"));
    assert_eq!(emd_in(&mut s, &H, &H, &[0.0, f64::NAN, 1.0, 0.0], 0).0, -1);
    assert_eq!(s.error(), "M: cost matrix must be finite");
    assert_eq!(emd_in(&mut s, &H, &H, &[0.0, 1.0, 1.0], 0).0, -1);
    assert_eq!(s.error(), "M: expected length 4, got 3");
    // a failure inside the solver: -2 (Error)
    assert_eq!(emd_in(&mut s, &w4, &w4, &c44, 1).0, -2);
    assert_eq!(s.error(), OtError::IterationLimit.to_string());
    // a buffer too small for the problem and its result: -2 (a defect, not an argument)
    s.reserve(0);
    assert_eq!(s.buffer().len(), 0);
    assert_eq!(s.run(2, 2, 4, 0), -2);
    assert_eq!(s.error(), "emd scratch holds 0 values, needs 21");
    assert_eq!(s.error_with(|_| String::new()), s.error());
    // reserving less keeps the buffer
    let at = s.reserve(32);
    assert_eq!((s.reserve(8), s.buffer().len()), (at, 32));
}

#[test]
fn one_d_and_sliced_paths() {
    assert!(
        (wasserstein_1d_solve(&[0.0], &[3.0], &[1.0], &[1.0], 2.0).unwrap() - 9.0).abs() < 1e-14
    );
    assert_eq!(
        wasserstein_1d_solve(&[0.0], &[3.0], &[1.0], &[1.0], 0.0)
            .unwrap_err()
            .error,
        invalid("p", 0.0)
    );
    let w = [0.5, 0.5];
    assert_eq!(
        sliced_wasserstein_solve(
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            2,
            &w,
            &w,
            &[1.0, 0.0],
            2.0
        )
        .unwrap(),
        0.0
    );
    assert!(sliced_wasserstein_solve(&[0.0], &[0.0], 0, &[1.0], &[1.0], &[1.0], 2.0).is_err());
}

#[test]
fn unbalanced_barycenter_gromov_paths() {
    // [cost, mass, iterations, converged, f, g]
    let out = unbalanced_solve(&H, &H, &C2, 0.5, 1.0, 1000, 1e-10, 0.5).unwrap();
    assert_eq!(out.len(), 4 + 2 + 2);
    assert!(out[1] > 0.0 && out[1] <= 1.0 + 1e-9);
    assert_eq!(out[3], 1.0);
    let out = unbalanced_solve(&H, &H, &C2, 0.5, 1.0, 1, 1e-15, 0.0).unwrap();
    assert_eq!(out[3], 0.0);
    assert_eq!(
        msg(unbalanced_solve(&H, &H, &C2, 0.5, 0.0, 10, 1e-9, 0.5).unwrap_err()),
        "regM must be positive (Infinity for balanced OT), got 0"
    );

    // [iterations, converged, change, residual, barycenter...]
    let hists = [1.0, 0.0, 0.0, 1.0];
    for debiased in [false, true] {
        let b = barycenter_detailed(&hists, 2, &C2, &H, 0.5, 1000, 1e-12, debiased).unwrap();
        assert_eq!(b.len(), 4 + 2);
        assert!(b[0] >= 1.0 && b[0] <= 1000.0);
        assert_eq!(b[1], 1.0);
        assert!(b[2] <= 1e-12 && b[3] <= 1e-12);
        assert!((b[4] - b[5]).abs() < 1e-9);
    }
    // a starved budget returns the iterate and says it did not converge
    let b = barycenter_detailed(
        &[0.9, 0.1, 0.1, 0.9],
        2,
        &C2,
        &[0.9, 0.1],
        0.1,
        1,
        1e-12,
        false,
    )
    .unwrap();
    assert_eq!((b[0], b[1]), (1.0, 0.0));
    assert!(b[4].is_finite() && b[5].is_finite());
    // a zero budget has no iterate to return: error, not NaN
    assert_eq!(
        msg(barycenter_detailed(&hists, 2, &C2, &H, 0.5, 0, 1e-12, false).unwrap_err()),
        "maxIter must be at least 1, got 0"
    );
    assert!(
        msg(barycenter_detailed(&hists, 2, &C2, &H, 1e-320, 10, 1e-12, false).unwrap_err())
            .starts_with(
                "reg must be large enough that the largest cost (at least 1) over reg is finite, got 0.0"
            )
    );

    // entropicGromovWasserstein(C1, C2, a, b): [cost, iterations, converged, change, marginal_error, plan...]
    let c3 = [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0];
    let w = [1.0 / 3.0; 3];
    for initial in [
        &[][..],
        &[
            1.0 / 3.0,
            0.0,
            0.0,
            0.0,
            1.0 / 3.0,
            0.0,
            0.0,
            0.0,
            1.0 / 3.0,
        ][..],
    ] {
        let r = gromov_detailed(&c3, &c3, &w, &w, 0.05, 1000, 1e-12, 1000, initial).unwrap();
        assert_eq!(r.len(), 5 + 9);
        assert!(r[0].is_finite() && r[0] >= -1e-12);
        assert_eq!(r[2], 1.0);
        assert!(r[3] <= 1e-12 && r[4] <= 1e-12);
    }
    // the structure at fault is named; ot-core's weight names are the API's
    assert_eq!(
        msg(gromov_detailed(&C2, &c3, &w, &w, 0.05, 10, 1e-9, 10, &[]).unwrap_err()),
        "C1: expected length 9, got 4"
    );
    assert_eq!(
        msg(gromov_detailed(&c3, &C2, &w, &w, 0.05, 10, 1e-9, 10, &[]).unwrap_err()),
        "C2: expected length 9, got 4"
    );
    assert_eq!(
        msg(gromov_detailed(&C2, &C2, &[-1.0, 1.0], &H, 0.05, 10, 1e-9, 10, &[]).unwrap_err()),
        "a: weights must be finite and non-negative"
    );
    assert_eq!(
        msg(gromov_detailed(&C2, &C2, &H, &H, 0.05, 10, 1e-9, 10, &[1.0]).unwrap_err()),
        "initialPlan: expected length 4, got 1"
    );
    assert_eq!(
        msg(
            gromov_detailed(&[0.0, 2.0, 1.0, 0.0], &C2, &H, &H, 0.05, 10, 1e-9, 10, &[])
                .unwrap_err()
        ),
        "C1[2] must be equal to the entry at the transposed position, within a relative 1e-12 \
         (the structure matrices must be symmetric), got 1"
    );
    // a non-finite entry is named with its structure and index
    assert_eq!(
        msg(gromov_detailed(
            &C2,
            &[0.0, 1.0, 1.0, f64::NAN],
            &H,
            &H,
            0.05,
            10,
            1e-9,
            10,
            &[]
        )
        .unwrap_err()),
        "C2[3] must be finite, got NaN"
    );
    assert_eq!(
        msg(
            gromov_detailed(&C2, &C2, &H, &H, 0.05, 10, 1e-9, 10, &[0.5, 0.0, 0.0, -0.5])
                .unwrap_err()
        ),
        "initialPlan[3] must be finite and non-negative, got -0.5"
    );
    let invalid_plan =
        gromov_detailed(&C2, &C2, &H, &H, 0.05, 10, 1e-9, 10, &[1.0, 0.0, 0.0, 0.0]).unwrap_err();
    assert_eq!(
        invalid_plan.error.to_string(),
        "The marginal error of initial_plan exceeds the allowed tolerance. Expected at most 1e-10 times the larger of the total mass \
         and 1 (a coupling of the two weight vectors), got 1"
    );
    assert_eq!(
        msg(invalid_plan),
        "The marginal error of initialPlan exceeds the allowed tolerance. Expected at most 1e-10 times the larger of the total mass \
         and 1 (a coupling of the two weight vectors), got 1"
    );
    assert_eq!(
        msg(gromov_detailed(
            &[0.0, 1e200, 1e200, 0.0],
            &C2,
            &H,
            &H,
            0.05,
            10,
            1e-9,
            10,
            &[]
        )
        .unwrap_err()),
        "the gradient of the objective overflows: rescale the structure matrices"
    );
    assert_eq!(
        gromov_detailed(&C2, &C2, &H, &H, 0.0, 10, 1e-9, 10, &[])
            .unwrap_err()
            .error,
        invalid("reg", 0.0)
    );
}

#[test]
fn persistence_paths() {
    let inf = f64::INFINITY;
    // (0,2) vs (0,4): matched directly, W_1 = 2 (L∞); the diagonal would cost 1 + 2
    let w = persistence_wasserstein_solve(&[0.0, 2.0], &[0.0, 4.0], 1.0, inf).unwrap();
    assert_eq!(w, vec![2.0, 0.0, 0.0]);
    // bottleneck 2 either way (pair, or both to the diagonal: max(1, 2))
    let b = persistence_bottleneck_solve(&[0.0, 2.0], &[0.0, 4.0]).unwrap();
    assert_eq!(b[0], 2.0);
    // against the empty diagram everything goes to the diagonal (-1)
    let w = persistence_wasserstein_solve(&[0.0, 2.0, 1.0, 5.0], &[], 2.0, 2.0).unwrap();
    assert!((w[0] - 10f64.sqrt()).abs() < 1e-15);
    assert_eq!(&w[1..], &[0.0, -1.0, 1.0, -1.0]);
    // essential points: matched by birth; differing counts give +inf, no pairs
    let w = persistence_wasserstein_solve(&[0.0, inf, 1.0, 2.0], &[3.0, inf, 1.0, 2.0], 1.0, inf)
        .unwrap();
    assert_eq!(w[0], 3.0);
    assert_eq!(
        persistence_bottleneck_solve(&[0.0, inf], &[]).unwrap(),
        vec![inf]
    );
    // errors name the diagrams D and E
    assert_eq!(
        msg(persistence_wasserstein_solve(&[0.0], &[], 1.0, 2.0).unwrap_err()),
        "D: expected length 0, got 1"
    );
    assert_eq!(
        persistence_bottleneck_solve(&[], &[2.0, 1.0])
            .unwrap_err()
            .error,
        OtError::InvalidDiagram("dgm2")
    );
    assert_eq!(
        msg(persistence_wasserstein_solve(&[], &[], 1.0, 0.5).unwrap_err()),
        "internalP must be ≥ 1 or Infinity, got 0.5"
    );
    assert_eq!(
        persistence_wasserstein_solve(&[], &[], 0.5, 2.0)
            .unwrap_err()
            .error,
        invalid("order", 0.5)
    );
}

#[test]
fn matmul_f32_product_and_errors() {
    // [[1, 2], [3, 4]] · [[5, 6], [7, 8]]
    assert_eq!(
        matmul_f32(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, 2, 2).unwrap(),
        vec![19.0, 22.0, 43.0, 50.0]
    );
    assert_eq!(
        matmul_f32(&[1.0], &[1.0], 1, 1, 0).unwrap_err().error,
        OtError::Empty("matrix")
    );
}

#[test]
fn emd_verify_verdicts_reasons_and_problems() {
    use ot_core::certificate::JsSpelling as Js;
    let (a, b, c) = ([0.4, 0.6], H, [1.0, 3.0, 2.0, 1.0]);
    let (plan, u, v) = ([0.4, 0.0, 0.1, 0.5], [0.0, 1.0], [1.0, 0.0]);
    let cost = 0.4 + 0.2 + 0.5;
    assert_eq!(
        emd_verify(&a, &b, &c, &plan, cost, &u, &v, 1e-12, &Js),
        Ok(String::new())
    );
    assert_eq!(
        emd_verify(&a, &b, &c, &plan, cost, &u, &v[..1], 1e-12, &Js),
        Ok("v: expected length 2, got 1".to_string())
    );
    assert_eq!(
        emd_verify(&a, &b, &c, &plan, f64::NAN, &u, &v, 1e-12, &Js),
        Ok("reported cost NaN is not finite".to_string())
    );
    assert_eq!(
        emd_verify(&a, &[1.0, 1.0], &c, &plan, cost, &u, &v, 1e-12, &Js),
        Err("balanced OT needs equal mass: sum(a)=1, sum(b)=2".to_string())
    );
    assert_eq!(
        emd_verify(&a, &b, &c, &plan, cost, &u, &v, -1.0, &Js),
        Err("tol must be finite and non-negative, got -1".to_string())
    );
}

#[test]
fn directions_in_pieces_equal_one_call() {
    use ot_core::directions::random_directions;
    let mut s = DirectionsScratch::new();
    let e = s.fill(3).unwrap_err();
    assert!(e.is_argument());
    assert_eq!(
        e.message_with(|v| v.to_string()),
        "rows must be requested after the stream is started, got 3"
    );
    for (d, seed) in [
        (0, 1.0),
        (3, 1.5),
        (3, 9_007_199_254_740_992.0),
        (3, f64::NAN),
        (3, f64::INFINITY),
    ] {
        let e = s.start(d, seed).unwrap_err();
        assert!(e.is_argument(), "d={d} seed={seed}");
    }
    for (d, seed) in [
        (1, 1.0),
        (3, -1.0),
        (5, 4_294_967_296.0),
        (17, -9_007_199_254_740_991.0),
    ] {
        let whole = random_directions(40, d, seed as i64).unwrap();
        s.start(d, seed).unwrap();
        let mut got = Vec::new();
        for rows in [1, 7, 32] {
            let address = s.fill(rows).unwrap();
            assert_eq!(address, s.buffer().as_ptr() as usize);
            got.extend_from_slice(&s.buffer()[..rows * d]);
        }
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&whole), "d={d} seed={seed}");
    }
    // a piece that cannot be allocated is an error, not an abort
    s.start(2, 1.0).unwrap();
    let e = s.fill(usize::MAX).unwrap_err();
    assert_eq!(
        e.message_with(|v| v.to_string()),
        "d must be small enough that one piece of directions fits in memory, got 2"
    );
    // the calling convention: addresses as numbers, −1 and a message
    let mut t = DirectionsScratch::new();
    assert_eq!(t.error_with(|v| v.to_string()), "");
    assert_eq!(t.next(1), -1.0);
    assert_eq!(t.first(0, 1.0, 1), -1.0);
    assert_eq!(
        t.error_with(|v| v.to_string()),
        "d must be at least 1, got 0"
    );
    let a = t.first(4, 7.0, 3);
    assert_eq!(a, t.buffer().as_ptr() as usize as f64);
    let b = t.next(2);
    assert!(b >= 0.0);
    assert_eq!(t.buffer()[..8], random_directions(5, 4, 7).unwrap()[12..]);
    // a buffer longer than DIRECTIONS_KEEP is released by the next start
    s.start(1, 1.0).unwrap();
    s.fill(DIRECTIONS_KEEP + 1).unwrap();
    assert_eq!(s.buffer().len(), DIRECTIONS_KEEP + 1);
    s.start(2, 1.0).unwrap();
    assert!(s.buffer().is_empty());
    s.fill(2).unwrap();
    assert_eq!(s.buffer().len(), 4);
    s.start(2, 1.0).unwrap();
    assert_eq!(s.buffer().len(), 4, "a small buffer is kept");
}

#[test]
fn dense_diagram_limit_names_the_callable_alternative_in_each_language() {
    let d = [0.0, 1.0].repeat(4097);
    let failure = persistence_wasserstein_solve(&d, &d, 1.0, 2.0).unwrap_err();
    let rust = failure.error.to_string();
    assert!(rust.starts_with("persistence::wasserstein exceeds the cost-entry limit. Use fewer points or persistence::bottleneck."));
    assert!(rust.contains("16777216"));
    let js = msg(failure);
    assert!(js.starts_with("diagramWasserstein needs "));
    assert!(js.contains("16777216"));
    assert!(js.ends_with("or diagramBottleneck"));
}
