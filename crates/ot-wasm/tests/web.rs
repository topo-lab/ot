//! The `#[wasm_bindgen]` wrappers themselves, executed as real wasm in Node
//! via `wasm-bindgen-test-runner` (`cargo test -p ot-wasm --target wasm32-unknown-unknown`).
#![cfg(target_arch = "wasm32")]

use ot_core::emd::{emd, verify, EmdOptions};
use ot_core::OtError;
use ot_wasm::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_test::*;

const H: [f64; 2] = [0.5, 0.5];
const C2: [f64; 4] = [0.0, 1.0, 1.0, 0.0];

#[wasm_bindgen_test]
fn version_is_semver() {
    assert!(version().split('.').count() >= 3);
}

/// The class and message of the JS error a wrapper threw.
fn thrown(e: wasm_bindgen::JsValue) -> (bool, String) {
    let range = e.is_instance_of::<js_sys::RangeError>();
    (range, String::from(js_sys::Error::from(e).message()))
}

#[wasm_bindgen_test]
fn every_export_runs_and_errors_are_js_errors() {
    assert_eq!(pairwise_cost(&[0.0], &[3.0], 1, 0, 2.0).unwrap(), vec![9.0]);
    assert!(pairwise_cost(&[0.0], &[3.0], 0, 0, 2.0).is_err());

    // [cost, dual_value, marginal_error, iterations, converged, f, g]
    let s = sinkhorn_solve(&H, &H, &C2, 0.5, 1000, 1e-12, 0.5, 0).unwrap();
    assert_eq!(s.len(), 9);
    assert!(s[4] == 1.0 && s[3] > 0.0 && s[2] < 1e-9);
    assert!(s[1].is_finite());
    let sigma = 1.0 / (1.0 + (-1.0f64 / 0.5).exp());
    assert!((s[0] - (1.0 - sigma)).abs() < 1e-8);
    let (f, g) = (&s[5..7], &s[7..9]);
    // an argument out of range is a RangeError naming the TypeScript parameter
    let e = sinkhorn_solve(&H, &H, &C2, 0.0, 10, 1e-9, 0.5, 0)
        .err()
        .unwrap();
    assert_eq!(thrown(e), (true, "invalid parameter reg=0".to_string()));
    let e = sinkhorn_solve(&H, &H, &[1.0], 0.5, 10, 1e-9, 0.5, 0)
        .err()
        .unwrap();
    assert_eq!(thrown(e), (true, "M: expected length 4, got 1".to_string()));
    let p = sinkhorn_plan(&H, &H, &C2, f, g, 0.5).unwrap();
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    assert!(sinkhorn_plan(&H, &H, &C2, &[0.0], g, 0.5).is_err());

    // emd: the scratch exports, written and read through a view of wasm
    // memory as the TypeScript wrapper does
    let view = || {
        let memory = wasm_bindgen::memory().unchecked_into::<js_sys::WebAssembly::Memory>();
        js_sys::Float64Array::new(&memory.buffer())
    };
    let at = emd_reserve(2 + 2 + 4 + 3 * 4 + 1) / 8;
    for (k, &x) in [0.4, 0.6, 0.5, 0.5, 1.0, 3.0, 2.0, 1.0].iter().enumerate() {
        view().set_index((at + k) as u32, x);
    }
    assert_eq!(emd_run(2, 2, 4, 0), 3);
    let out: Vec<f64> = (0..13)
        .map(|k| view().get_index((at + 8 + k) as u32))
        .collect();
    // [cost, pivots, k, support (k), mass (k), u (n), v (m)]
    assert!((out[0] - 1.1).abs() < 1e-12);
    assert_eq!(&out[1..6], &[0.0, 3.0, 0.0, 2.0, 3.0]);
    view().set_index(at as u32, -1.0);
    assert_eq!(emd_run(2, 2, 4, 0), -1);
    assert!(emd_error().contains("weights"));
    assert_eq!(emd_run(100, 100, 10000, 0), -2);
    assert!(emd_error().starts_with("emd scratch holds"));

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
    let e = unbalanced_solve(&H, &H, &C2, 0.5, 0.0, 10, 1e-9, 0.5)
        .err()
        .unwrap();
    assert_eq!(thrown(e), (true, "invalid parameter regM=0".to_string()));

    let pw = persistence_wasserstein(&[0.0, 2.0], &[0.0, 4.0], 1.0, f64::INFINITY).unwrap();
    assert_eq!(pw, vec![2.0, 0.0, 0.0]);
    let e = persistence_wasserstein(&[2.0, 1.0], &[], 1.0, 2.0)
        .err()
        .unwrap();
    assert!(thrown(e).1.starts_with("D: diagram points"));
    let pb = persistence_bottleneck(&[0.0, 2.0, 1.0, 5.0], &[]).unwrap();
    assert_eq!(pb, vec![2.0, 0.0, -1.0, 1.0, -1.0]);
    assert!(persistence_bottleneck(&[0.0], &[]).is_err());

    // f32 product: [[1, 2], [3, 4]] · [[5, 6], [7, 8]]
    let c = matmul_f32(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0], 2, 2, 2).unwrap();
    assert_eq!(c, vec![19.0f32, 22.0, 43.0, 50.0]);
    let e = matmul_f32(&[1.0, 2.0], &[1.0], 2, 1, 2).err().unwrap();
    assert!(thrown(e).1.contains("b: expected length 2"));
}

/// Least `Σ C_iσ(i)` over the permutations of `0..n` (brute force).
fn brute(n: usize, c: &[f64]) -> f64 {
    fn rec(i: usize, n: usize, c: &[f64], used: &mut [bool], acc: f64, best: &mut f64) {
        if i == n {
            *best = best.min(acc);
            return;
        }
        for j in 0..n {
            if !used[j] {
                used[j] = true;
                rec(i + 1, n, c, used, acc + c[i * n + j], best);
                used[j] = false;
            }
        }
    }
    let mut best = f64::INFINITY;
    rec(0, n, c, &mut vec![false; n], 0.0, &mut best);
    best
}

#[wasm_bindgen_test]
fn assignments_in_wasm_are_optimal() {
    // The SIMD kernels of the assignment path (wasm only): every size up to
    // 13 (all remainders of the four-column steps), continuous, integer
    // (ties: the lanes report them) and negative costs; brute force up to 7,
    // the LP certificate always; NaN and infinities in every position.
    let mut s: u64 = 0x2545F4914F6CDD1D;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for n in 1..=13usize {
        for kind in 0..3 {
            let c: Vec<f64> = (0..n * n)
                .map(|_| match kind {
                    0 => next(),
                    1 => (next() * 3.0).floor(),
                    _ => next() - 0.5,
                })
                .collect();
            let a = vec![1.0 / n as f64; n];
            let r = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
            assert_eq!(r.pivots, 0, "n={n} kind={kind}");
            assert_eq!(verify(&a, &a, &c, &r, 1e-12), Ok(()), "n={n} kind={kind}");
            if n <= 7 {
                let want = brute(n, &c) / n as f64;
                assert!(
                    (r.cost - want).abs() <= 1e-14 * want.abs().max(1.0),
                    "n={n}"
                );
            }
        }
    }
    for n in [1usize, 2, 3, 4, 5, 8, 9] {
        for e in 0..n * n {
            for bad in [f64::NAN, f64::INFINITY] {
                let mut c = vec![1.0; n * n];
                c[e] = bad;
                let a = vec![1.0 / n as f64; n];
                let r = emd(&a, &a, &c, &EmdOptions::default());
                assert_eq!(r.unwrap_err(), OtError::InvalidCost, "n={n} e={e}");
            }
        }
    }
}

#[wasm_bindgen_test]
fn detailed_exports_report_convergence_and_errors() {
    let d = sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, 0.5, 1000, 1e-12, 0.5).unwrap();
    assert_eq!(d.len(), 7);
    assert!(d[0].abs() < 1e-8);
    assert_eq!(d[4], 1.0);
    assert!(sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &C2, 0.0, 10, 1e-12, 0.0).is_err());
    let e = sinkhorn_divergence_detailed(&H, &H, &C2, &C2, &[1.0], 0.5, 10, 1e-12, 0.0)
        .err()
        .unwrap();
    assert_eq!(
        thrown(e),
        (true, "MYY: expected length 4, got 1".to_string())
    );
    let b = barycenter_detailed(&H, 2, &C2, &[1.0], 0.5, 1000, 1e-12, true).unwrap();
    assert_eq!(b.len(), 6);
    assert_eq!(b[1], 1.0);
    assert!(barycenter_detailed(&H, 2, &C2, &[1.0], 0.0, 10, 1e-12, true).is_err());
    let e = barycenter_detailed(&H, 2, &C2, &[1.0], 0.5, 0, 1e-12, false)
        .err()
        .unwrap();
    assert_eq!(thrown(e), (true, "invalid parameter maxIter=0".to_string()));
    // gromovWasserstein(C1, C2, a, b)
    let g = gromov_detailed(
        &C2,
        &C2,
        &H,
        &H,
        0.05,
        1000,
        1e-12,
        1000,
        &[0.5, 0.0, 0.0, 0.5],
    )
    .unwrap();
    assert_eq!(g.len(), 9);
    assert_eq!(g[2], 1.0);
    assert!(gromov_detailed(&C2, &C2, &H, &H, 0.0, 10, 1e-12, 10, &[]).is_err());
    let e = gromov_detailed(&C2, &[0.0], &H, &H, 0.05, 10, 1e-12, 10, &[])
        .err()
        .unwrap();
    assert_eq!(
        thrown(e),
        (true, "C2: expected length 4, got 1".to_string())
    );
}

#[wasm_bindgen_test]
fn a_failure_inside_the_engine_is_an_error_not_a_range_error() {
    // the pivot guard: -2 from emd_run (the TypeScript wrapper throws an Error)
    let (w4, c44) = (
        [0.1, 0.2, 0.3, 0.4],
        (0..16).map(|e| ((e * 7) % 11) as f64).collect::<Vec<_>>(),
    );
    let view = || {
        let memory = wasm_bindgen::memory().unchecked_into::<js_sys::WebAssembly::Memory>();
        js_sys::Float64Array::new(&memory.buffer())
    };
    let at = emd_reserve(4 + 4 + 16 + 3 * 8 + 1) / 8;
    for (k, &x) in w4.iter().chain(&w4).chain(&c44).enumerate() {
        view().set_index((at + k) as u32, x);
    }
    assert_eq!(emd_run(4, 4, 16, 1), -2);
    assert_eq!(emd_error(), OtError::IterationLimit.to_string());
}
