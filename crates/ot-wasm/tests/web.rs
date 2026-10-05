//! The `#[wasm_bindgen]` wrappers themselves, executed as real wasm in Node
//! via `wasm-bindgen-test-runner` (`cargo test -p ot-wasm --target wasm32-unknown-unknown`).
#![cfg(target_arch = "wasm32")]

use ot_wasm::*;
use wasm_bindgen_test::*;

const H: [f64; 2] = [0.5, 0.5];
const C2: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

#[wasm_bindgen_test]
fn version_is_semver() {
    assert!(version().split('.').count() >= 3);
}

#[wasm_bindgen_test]
fn every_export_runs_and_errors_are_js_errors() {
    assert_eq!(pairwise_cost(&[0.0], &[3.0], 1, 0, 2.0).unwrap(), vec![9.0]);
    assert!(pairwise_cost(&[0.0], &[3.0], 0, 0, 2.0).is_err());

    // [transport_cost, dual_value, marginal_error, iterations, converged, f, g]
    let s = sinkhorn_solve(&H, &H, &C2, 0.5, 1000, 1e-12, 0.5, 0).unwrap();
    assert_eq!(s.len(), 9);
    assert!(s[4] == 1.0 && s[3] > 0.0 && s[2] < 1e-9);
    assert!(s[1].is_finite());
    let sigma = 1.0 / (1.0 + (-1.0f64 / 0.5).exp());
    assert!((s[0] - (1.0 - sigma)).abs() < 1e-8);
    let (f, g) = (&s[5..7], &s[7..9]);
    let e = sinkhorn_solve(&H, &H, &C2, 0.0, 10, 1e-9, 0.5, 0)
        .err()
        .unwrap();
    let msg = js_sys::Error::from(e).message();
    assert!(String::from(msg).contains("reg"));
    let p = sinkhorn_plan(&H, &H, &C2, f, g, 0.5).unwrap();
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(sinkhorn_plan(&H, &H, &C2, &[0.0], g, 0.5).is_err());
    let d = sinkhorn_divergence_solve(&H, &H, &C2, &C2, &C2, 0.5, 1000, 1e-12, 0.5).unwrap();
    assert!(d[0].abs() < 1e-8);
    assert!(sinkhorn_divergence_solve(&H, &H, &C2, &C2, &[1.0], 0.5, 10, 1e-9, 0.5).is_err());

    // [cost, pivots, k, support (k), mass (k), u (n), v (m)]
    let r = emd_solve(&[0.4, 0.6], &H, &[1.0, 3.0, 2.0, 1.0], 0).unwrap();
    assert!((r[0] - 1.1).abs() < 1e-12);
    assert_eq!(&r[1..6], &[0.0, 3.0, 0.0, 2.0, 3.0]);
    assert_eq!(r.len(), 13);
    let plan = [r[6], 0.0, r[7], r[8]];
    assert!((plan[0] - 0.4).abs() < 1e-15 && (plan[2] - 0.1).abs() < 1e-15);
    let (u, v) = (&r[9..11], &r[11..13]);
    assert_eq!(
        emd_verify(
            &[0.4, 0.6],
            &H,
            &[1.0, 3.0, 2.0, 1.0],
            &plan,
            r[0],
            u,
            v,
            1e-12
        ),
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
    assert!(emd_solve(&[1.0], &[2.0], &[1.0], 0).is_err());

    assert!(
        (wasserstein_1d_solve(&[0.0], &[3.0], &[1.0], &[1.0], 2.0).unwrap() - 9.0).abs() < 1e-14
    );
    assert!(wasserstein_1d_solve(&[0.0], &[3.0], &[1.0], &[1.0], 0.0).is_err());
    assert_eq!(
        sliced_wasserstein_solve(
            &[0.0, 0.0],
            &[0.0, 0.0],
            2,
            &[1.0],
            &[1.0],
            &[1.0, 0.0],
            2.0
        )
        .unwrap(),
        0.0
    );
    assert!(sliced_wasserstein_solve(&[0.0], &[0.0], 0, &[1.0], &[1.0], &[1.0], 2.0).is_err());

    let u = unbalanced_solve(&H, &H, &C2, 0.5, 1.0, 1000, 1e-10, 0.5).unwrap();
    assert_eq!(u.len(), 8);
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
    assert!(barycenter_solve(&[1.0], 2, &C2, &[1.0], 0.5, 10, 1e-9, false).is_err());

    let d1 = [0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0];
    let w = [1.0 / 3.0; 3];
    let g = gromov_solve(&d1, &w, &d1, &w, 0.05, 100, 1e-9).unwrap();
    assert_eq!(g.len(), 12);
    assert!(gromov_solve(&d1, &w, &d1, &w, 0.0, 100, 1e-9).is_err());

    let pw = persistence_wasserstein(&[0.0, 2.0], &[0.0, 4.0], 1.0, f64::INFINITY).unwrap();
    assert_eq!(pw, vec![2.0, 0.0, 0.0]);
    let e = persistence_wasserstein(&[2.0, 1.0], &[], 1.0, 2.0)
        .err()
        .unwrap();
    assert!(String::from(js_sys::Error::from(e).message()).contains("dgm1"));
    let pb = persistence_bottleneck(&[0.0, 2.0, 1.0, 5.0], &[]).unwrap();
    assert_eq!(pb, vec![2.0, 0.0, -1.0, 1.0, -1.0]);
    assert!(persistence_bottleneck(&[0.0], &[]).is_err());

    // f32 product: [[1, 2], [3, 4]] · [[5, 6], [7, 8]]
    let c = matmul_f32(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, 2, 2).unwrap();
    assert_eq!(c, vec![19.0f32, 22.0, 43.0, 50.0]);
    let e = matmul_f32(&[1.0, 2.0], &[1.0], 2, 1, 2).err().unwrap();
    assert!(String::from(js_sys::Error::from(e).message()).contains("b: expected length 2"));
}
