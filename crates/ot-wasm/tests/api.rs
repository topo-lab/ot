//! Native tests of the binding logic (`ot_wasm::api`): every function, every
//! option code, every error path.

use ot_core::cost::Metric;
use ot_core::OtError;
use ot_wasm::api::*;

#[test]
fn detailed_solver_layouts_preserve_diagnostics_and_old_exports() {
    let h = [0.5, 0.5];
    let c = [0.0, 1.0, 1.0, 0.0];
    let detailed = barycenter_detailed(&h, 2, &c, &[1.0], 0.5, 10000, 1e-12, true).unwrap();
    let old = barycenter_solve(&h, 2, &c, &[1.0], 0.5, 10000, 1e-12, true).unwrap();
    assert_eq!(&detailed[..2], &old[..2]);
    assert_eq!(&detailed[4..], &old[2..]);
    assert!(detailed[2] <= 1e-12 && detailed[3] <= 1e-12);
    for initial in [&[][..], &[0.5, 0.0, 0.0, 0.5][..]] {
        let r = gromov_detailed(&c, &h, &c, &h, 0.05, 1000, 1e-12, 1000, initial).unwrap();
        assert_eq!(r.len(), 9);
        assert_eq!(r[2], 1.0);
        assert!(r[3] <= 1e-12 && r[4] <= 1e-12);
    }
    assert!(barycenter_detailed(&h, 2, &c, &[1.0], f64::INFINITY, 10, 1e-12, true).is_err());
    assert!(gromov_detailed(&c, &h, &c, &h, 0.05, 10, f64::NAN, 10, &[]).is_err());
}

const H: [f64; 2] = [0.5, 0.5];
const C2: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

#[test]
fn divergence_diagnostics_preserve_legacy_prefix_and_budget_status() {
    let d = sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, 0.5, 1000, 1e-12, 0.5).unwrap();
    let old = sinkhorn_divergence_solve(&H, &H, &C2, &C2, &C2, 0.5, 1000, 1e-12, 0.5).unwrap();
    assert_eq!(&d[..4], &old);
    assert_eq!(d[4], 1.0);
    assert!(d[5] <= 1e-12 && d[6] > 0.0);
    let starved = sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, 0.5, 0, 1e-12, 0.0).unwrap();
    assert_eq!(starved[4], 0.0);
    assert_eq!(starved[6], 0.0);
    assert!(sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, 0.0, 10, 1e-12, 0.0).is_err());
    assert!(sinkhorn_divergence_detailed(&H, &H, &C2, &[1.0], &C2, 0.5, 10, 1e-12, 0.0).is_err());
    assert!(sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &[1.0], 0.5, 10, 1e-12, 0.0).is_err());
}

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

/// Writes `a`, `b`, `cost` into a scratch and runs it; the output slice.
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
        ot_core::emd::verify(&[0.4, 0.6], &H, &c, &res, 1e-12),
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
    // errors leave -1 and a message
    assert_eq!(emd_in(&mut s, &[1.0], &[2.0], &[1.0], 0).0, -1);
    assert!(s.error().contains("equal mass"));
    assert_eq!(emd_in(&mut s, &w4, &w4, &c44, 1).0, -1);
    assert_eq!(s.error(), OtError::IterationLimit.to_string());
    assert_eq!(emd_in(&mut s, &H, &H, &[0.0, f64::NAN, 1.0, 0.0], 0).0, -1);
    assert_eq!(s.error(), OtError::InvalidCost.to_string());
    assert_eq!(emd_in(&mut s, &H, &H, &[0.0, 1.0, 1.0], 0).0, -1);
    assert!(s.error().contains("cost: expected length 4"));
    // a buffer too small for the problem and its result
    s.reserve(0);
    assert_eq!(s.buffer().len(), 0);
    assert_eq!(s.run(2, 2, 4, 0), -1);
    assert_eq!(s.error(), "emd scratch holds 0 values, needs 21");
    // reserving less keeps the buffer
    let at = s.reserve(32);
    assert_eq!((s.reserve(8), s.buffer().len()), (at, 32));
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

    // Packed as [iterations, converged, barycenter...] (same convention as the
    // unbalanced and Gromov exports) so convergence is never hidden from JS.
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
    assert_eq!(b.len(), 2 + 2);
    assert!(b[0] >= 1.0 && b[0] <= 1000.0);
    assert_eq!(b[1], 1.0);
    assert!((b[2] - b[3]).abs() < 1e-9);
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
    assert!((b[2] - b[3]).abs() < 1e-9);
    // a starved budget returns the iterate and says it did not converge
    let b = barycenter_solve(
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
    assert_eq!(b[0], 1.0);
    assert_eq!(b[1], 0.0);
    assert!(b[2].is_finite() && b[3].is_finite());
    // a zero budget has no iterate to return: error, not NaN
    assert_eq!(
        barycenter_solve(
            &[1.0, 0.0, 0.0, 1.0],
            2,
            &C2,
            &[0.5, 0.5],
            0.5,
            0,
            1e-12,
            false
        )
        .unwrap_err(),
        OtError::InvalidParameter("max_iter", 0.0)
    );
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
