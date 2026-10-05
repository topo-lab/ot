//! Native tests of the binding logic (`ot_wasm::api`): every function, every
//! option code, every error path.

use ot_core::cost::Metric;
use ot_core::OtError;
use ot_wasm::api::*;

const H: [f64; 2] = [0.5, 0.5];
const C2: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

#[test]
fn metric_codes() {
    assert_eq!(metric_from(0, 2.0), Metric::SqEuclidean);
    assert_eq!(metric_from(1, 2.0), Metric::Euclidean);
    assert_eq!(metric_from(2, 3.0), Metric::MinkowskiP(3.0));
    assert_eq!(metric_from(99, 2.0), Metric::SqEuclidean);
    assert_eq!(
        pairwise_cost(&[0.0, 0.0], &[3.0, 4.0], 2, 1, 2.0).unwrap(),
        vec![5.0]
    );
    assert!(pairwise_cost(&[0.0], &[1.0], 0, 0, 2.0).is_err());
}

#[test]
fn sinkhorn_paths() {
    // log + scaling
    let r = sinkhorn_solve(&H, &H, &C2, 0.5, 1000, 1e-12, 0.5, 0).unwrap();
    // [transport_cost, dual_value, marginal_error, iterations, converged, f, g]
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
    // error
    assert_eq!(
        sinkhorn_solve(&H, &H, &C2, 0.0, 10, 1e-9, 0.5, 0).unwrap_err(),
        OtError::InvalidParameter("reg", 0.0)
    );
    // plan
    let p = sinkhorn_plan(&H, &H, &C2, f, g, 0.5).unwrap();
    let mass: f64 = p.iter().sum();
    assert!((mass - 1.0).abs() < 1e-9);
    assert!(matches!(
        sinkhorn_plan(&H, &H, &C2, &[0.0], g, 0.5),
        Err(OtError::Shape { what: "f", .. })
    ));
    assert!(matches!(
        sinkhorn_plan(&H, &H, &C2, f, &[0.0], 0.5),
        Err(OtError::Shape { what: "g", .. })
    ));
    assert!(matches!(
        sinkhorn_plan(&H, &H, &[0.0], f, g, 0.5),
        Err(OtError::Shape { what: "cost", .. })
    ));
    assert_eq!(
        sinkhorn_plan(&H, &H, &C2, f, g, 0.0).unwrap_err(),
        OtError::InvalidParameter("reg", 0.0)
    );
    // divergence
    let s = sinkhorn_divergence_solve(&H, &H, &C2, &C2, &C2, 0.5, 1000, 1e-12, 0.5).unwrap();
    assert_eq!(s.len(), 4);
    assert!(s[0].abs() < 1e-8);
    assert!(sinkhorn_divergence_solve(&H, &H, &C2, &C2, &[1.0], 0.5, 10, 1e-9, 0.5).is_err());
}

#[test]
fn emd_paths() {
    // [cost, pivots, k, support (k), mass (k), u (n), v (m)]
    let c = [1.0, 3.0, 2.0, 1.0];
    let r = emd_solve(&[0.4, 0.6], &H, &c, 0).unwrap();
    assert!((r[0] - 1.1).abs() < 1e-12);
    assert_eq!(r[1], 0.0); // the greedy start is the optimum here
    assert_eq!(r[2], 3.0);
    assert_eq!(&r[3..6], &[0.0, 2.0, 3.0]); // P = [[0.4, 0], [0.1, 0.5]]
    for (m, want) in r[6..9].iter().zip([0.4, 0.1, 0.5]) {
        assert!((m - want).abs() < 1e-15); // masses on the 2⁻ᴷ grid
    }
    assert_eq!(r.len(), 9 + 2 + 2);
    let (u, v) = (&r[9..11], &r[11..13]);
    let plan = [r[6], 0.0, r[7], r[8]];
    assert_eq!(
        emd_verify(&[0.4, 0.6], &H, &c, &plan, r[0], u, v, 1e-12),
        ""
    );
    assert!(!emd_verify(
        &[0.4, 0.6],
        &H,
        &[1.0, 3.0, 2.0, 5.0],
        &plan,
        r[0],
        u,
        v,
        1e-12
    )
    .is_empty());
    // equal masses on a square problem: the assignment search, no pivots
    let a = emd_solve(&H, &H, &C2, 0).unwrap();
    assert_eq!(&a[..9], &[0.0, 0.0, 2.0, 0.0, 3.0, 0.5, 0.5, 0.0, 0.0]);
    // unequal masses: the simplex
    let (w4, c44) = (
        [0.1, 0.2, 0.3, 0.4],
        (0..16).map(|e| ((e * 7) % 11) as f64).collect::<Vec<_>>(),
    );
    assert!(emd_solve(&w4, &w4, &c44, 0).unwrap()[1] > 1.0);
    assert_eq!(
        emd_solve(&[1.0], &[2.0], &[1.0], 0).unwrap_err(),
        OtError::MassMismatch {
            sum_a: 1.0,
            sum_b: 2.0
        }
    );
    assert_eq!(
        emd_solve(&w4, &w4, &c44, 1).unwrap_err(),
        OtError::IterationLimit
    );
}

#[test]
fn one_d_and_sliced_paths() {
    assert!(
        (wasserstein_1d_solve(&[0.0], &[3.0], &[1.0], &[1.0], 2.0).unwrap() - 9.0).abs() < 1e-14
    );
    assert!(wasserstein_1d_solve(&[0.0], &[3.0], &[1.0], &[1.0], 0.0).is_err());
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
    let out = unbalanced_solve(&H, &H, &C2, 0.5, 1.0, 1000, 1e-10, 0.5).unwrap();
    assert_eq!(out.len(), 4 + 2 + 2);
    assert!(out[1] > 0.0 && out[1] <= 1.0 + 1e-9);
    assert_eq!(out[3], 1.0);
    let out = unbalanced_solve(&H, &H, &C2, 0.5, 1.0, 1, 1e-15, 0.0).unwrap();
    assert_eq!(out[3], 0.0);
    assert!(unbalanced_solve(&H, &H, &C2, 0.0, 1.0, 10, 1e-9, 0.5).is_err());

    let b = barycenter_solve(
        &[1.0, 0.0, 0.0, 1.0],
        2,
        &C2,
        &[0.5, 0.5],
        0.5,
        1000,
        1e-12,
        false,
    )
    .unwrap();
    assert!((b[0] - b[1]).abs() < 1e-9);
    let b = barycenter_solve(
        &[1.0, 0.0, 0.0, 1.0],
        2,
        &C2,
        &[0.5, 0.5],
        0.5,
        1000,
        1e-12,
        true,
    )
    .unwrap();
    assert!((b[0] - b[1]).abs() < 1e-9);
    assert!(barycenter_solve(&[1.0], 2, &C2, &[1.0], 0.5, 10, 1e-9, false).is_err());

    let d1 = [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0];
    let w = [1.0 / 3.0; 3];
    let out = gromov_solve(&d1, &w, &d1, &w, 0.05, 100, 1e-9).unwrap();
    assert_eq!(out.len(), 3 + 9);
    assert!(out[0].is_finite() && out[0] >= -1e-12);
    assert!(gromov_solve(&d1, &w, &d1, &w, 0.0, 100, 1e-9).is_err());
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
    // errors
    assert!(matches!(
        persistence_wasserstein_solve(&[0.0], &[], 1.0, 2.0),
        Err(OtError::Shape { what: "dgm1", .. })
    ));
    assert_eq!(
        persistence_bottleneck_solve(&[], &[2.0, 1.0]).unwrap_err(),
        OtError::InvalidDiagram("dgm2")
    );
    assert_eq!(
        persistence_wasserstein_solve(&[], &[], 0.5, 2.0).unwrap_err(),
        OtError::InvalidParameter("order", 0.5)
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
        matmul_f32(&[1.0], &[1.0], 1, 1, 0),
        Err(OtError::Empty("matrix"))
    );
}
