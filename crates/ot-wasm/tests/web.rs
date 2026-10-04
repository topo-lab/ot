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

    let s = sinkhorn_solve(&H, &H, &C2, 0.5, 1000, 1e-12, 0.5, 0).unwrap();
    assert!(s.converged() && s.iterations() > 0 && s.marginal_error() < 1e-9);
    assert_eq!(s.f().len(), 2);
    assert_eq!(s.g().len(), 2);
    assert!(s.dual_value().is_finite());
    let sigma = 1.0 / (1.0 + (-1.0f64 / 0.5).exp());
    assert!((s.transport_cost() - (1.0 - sigma)).abs() < 1e-8);
    let e = sinkhorn_solve(&H, &H, &C2, 0.0, 10, 1e-9, 0.5, 0)
        .err()
        .unwrap();
    let msg = js_sys::Error::from(e).message();
    assert!(String::from(msg).contains("reg"));
    let p = sinkhorn_plan(&H, &H, &C2, &s.f(), &s.g(), 0.5).unwrap();
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(sinkhorn_plan(&H, &H, &C2, &[0.0], &s.g(), 0.5).is_err());
    let d = sinkhorn_divergence_solve(&H, &H, &C2, &C2, &C2, 0.5, 1000, 1e-12, 0.5).unwrap();
    assert!(d[0].abs() < 1e-8);
    assert!(sinkhorn_divergence_solve(&H, &H, &C2, &C2, &[1.0], 0.5, 10, 1e-9, 0.5).is_err());

    let r = emd_solve(&[0.4, 0.6], &H, &[1.0, 3.0, 2.0, 1.0], 0).unwrap();
    assert!((r.cost() - 1.1).abs() < 1e-12);
    assert_eq!(r.plan().len(), 4);
    assert_eq!(r.u().len(), 2);
    assert_eq!(r.v().len(), 2);
    assert_eq!(r.pivots(), 0); // the greedy start is the optimum here
    assert_eq!(
        emd_verify(&[0.4, 0.6], &H, &[1.0, 3.0, 2.0, 1.0], &r, 1e-12),
        ""
    );
    assert!(!emd_verify(&[0.4, 0.6], &H, &[1.0, 3.0, 2.0, 5.0], &r, 1e-12).is_empty());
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
}
