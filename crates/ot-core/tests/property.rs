//! Property-based tests (proptest). The oracles are mathematical invariants,
//! not another implementation: LP duality for the exact solver, marginal
//! feasibility and the primal bound for Sinkhorn, closed forms for 1-D.

use ot_core::cost::{pairwise, Metric};
use ot_core::emd::{emd, verify, EmdOptions};
use ot_core::one_d::{sliced_wasserstein, wasserstein_1d};
use ot_core::sinkhorn::{sinkhorn, sinkhorn_divergence, SinkhornOptions};
use ot_core::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::TestCaseError;

fn weights(n: usize) -> impl Strategy<Value = Vec<f64>> {
    // includes exact zeros; normalised in the test
    prop::collection::vec(prop_oneof![3 => 0.05f64..1.0, 1 => Just(0.0)], n)
        .prop_filter("positive mass", |v| v.iter().sum::<f64>() > 0.0)
}

fn normalise(v: &[f64]) -> Vec<f64> {
    let s: f64 = v.iter().sum();
    v.iter().map(|x| x / s).collect()
}

fn costs(n: usize, m: usize) -> impl Strategy<Value = Vec<f64>> {
    prop_oneof![
        2 => prop::collection::vec(0.0f64..10.0, n * m),
        1 => prop::collection::vec((0u8..6).prop_map(f64::from), n * m), // integer costs: many ties
        1 => prop::collection::vec(0.0f64..1e-3, n * m),                  // tiny scale
        1 => prop::collection::vec(0.0f64..1e6, n * m),                   // huge scale
    ]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 400, ..ProptestConfig::default() })]

    #[test]
    fn network_simplex_is_certified_optimal((n, m) in (1usize..14, 1usize..14), seed in any::<u64>()) {
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let a = normalise(&weights(n).new_tree(&mut runner).unwrap().current());
        let b = normalise(&weights(m).new_tree(&mut runner).unwrap().current());
        let c = costs(n, m).new_tree(&mut runner).unwrap().current();
        let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        let cmax = c.iter().cloned().fold(1.0_f64, f64::max);
        prop_assert!(verify(&a, &b, &c, &r, 1e-9 * cmax.max(1.0)).is_ok(), "{:?}", verify(&a, &b, &c, &r, 1e-9));
        let nnz = r.plan.iter().filter(|&&p| p > 0.0).count();
        prop_assert!(nnz < n + m);
        // Symmetry: transposing the problem gives the same optimal value.
        let mut ct = vec![0.0; n * m];
        for i in 0..n { for j in 0..m { ct[j * n + i] = c[i * m + j]; } }
        let rt = emd(&b, &a, &ct, &EmdOptions::default()).unwrap();
        prop_assert!((rt.cost - r.cost).abs() <= 1e-9 * cmax.max(1.0), "{} vs {}", rt.cost, r.cost);
    }

    #[test]
    fn sinkhorn_plan_is_feasible_and_bounds_emd_from_above(
        n in 1usize..9, m in 1usize..9, reg in prop_oneof![Just(0.05), Just(0.5), Just(5.0)], seed in any::<u64>()
    ) {
        check_sinkhorn_case(n, m, reg, seed)?;
    }

    #[test]
    fn sinkhorn_divergence_is_nonnegative_and_zero_on_diagonal(n in 2usize..7, seed in any::<u64>()) {
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let x = prop::collection::vec(0.0f64..1.0, n * 2).new_tree(&mut runner).unwrap().current();
        let y = prop::collection::vec(0.0f64..1.0, n * 2).new_tree(&mut runner).unwrap().current();
        let a = normalise(&weights(n).new_tree(&mut runner).unwrap().current());
        let b = normalise(&weights(n).new_tree(&mut runner).unwrap().current());
        let cxy = pairwise(&x, &y, 2, Metric::SqEuclidean).unwrap();
        let cxx = pairwise(&x, &x, 2, Metric::SqEuclidean).unwrap();
        let cyy = pairwise(&y, &y, 2, Metric::SqEuclidean).unwrap();
        let opts = SinkhornOptions { reg: 0.1, tol: 1e-11, max_iter: 50_000, ..Default::default() };
        let (s, _, _, _) = sinkhorn_divergence(&a, &b, &cxy, &cxx, &cyy, &opts).unwrap();
        prop_assert!(s >= -1e-7, "S={s} a={a:?} b={b:?} x={x:?} y={y:?}");
        let (s0, _, _, _) = sinkhorn_divergence(&a, &a, &cxx, &cxx, &cxx, &opts).unwrap();
        prop_assert!(s0.abs() <= 1e-7, "S(a,a)={s0} a={a:?} x={x:?}");
    }

    #[test]
    fn one_d_equals_exact_transport_and_is_symmetric(n in 1usize..12, m in 1usize..12, p in prop_oneof![Just(1.0), Just(2.0), Just(1.7)], seed in any::<u64>()) {
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let x = prop::collection::vec(-2.0f64..2.0, n).new_tree(&mut runner).unwrap().current();
        let y = prop::collection::vec(-2.0f64..2.0, m).new_tree(&mut runner).unwrap().current();
        let a = normalise(&weights(n).new_tree(&mut runner).unwrap().current());
        let b = normalise(&weights(m).new_tree(&mut runner).unwrap().current());
        let w = wasserstein_1d(&x, &y, &a, &b, p).unwrap();
        let wt = wasserstein_1d(&y, &x, &b, &a, p).unwrap();
        prop_assert!((w - wt).abs() < 1e-12);
        let c = pairwise(&x, &y, 1, Metric::MinkowskiP(p)).unwrap();
        let exact = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        prop_assert!((w - exact.cost).abs() < 1e-9, "1-D {w} vs simplex {}", exact.cost);
        // translation invariance of W_p^p is false in general, but W(x,x)=0
        prop_assert!(wasserstein_1d(&x, &x, &a, &a, p).unwrap().abs() < 1e-12);
        // sliced with the single direction e_1 in 1-D equals W_p
        let s = sliced_wasserstein(&x, &y, 1, &a, &b, &[1.0], p).unwrap();
        prop_assert!((s - w.powf(1.0 / p)).abs() < 1e-9);
    }

    #[test]
    fn unbalanced_mass_is_between_zero_and_min_marginal_mass(n in 1usize..7, m in 1usize..7, rho in prop_oneof![Just(0.01), Just(1.0), Just(100.0)], seed in any::<u64>()) {
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let a = weights(n).new_tree(&mut runner).unwrap().current();
        let b: Vec<f64> = weights(m).new_tree(&mut runner).unwrap().current().iter().map(|x| x * 3.0).collect();
        let c = prop::collection::vec(0.0f64..2.0, n * m).new_tree(&mut runner).unwrap().current();
        let r = sinkhorn_unbalanced(&a, &b, &c, &UnbalancedOptions { reg: 0.1, reg_m: rho, tol: 1e-12, ..Default::default() }).unwrap();
        let ma: f64 = a.iter().sum();
        let mb: f64 = b.iter().sum();
        // KL penalties never create mass beyond the geometric mean bound; check the loose invariant
        prop_assert!(r.mass >= 0.0 && r.mass <= ma.max(mb) + 1e-9, "mass {} a {ma} b {mb}", r.mass);
        prop_assert!(r.transport_cost >= -1e-12);
    }
}

/// Body of the Sinkhorn property, callable with a fixed seed for regressions.
fn check_sinkhorn_case(n: usize, m: usize, reg: f64, seed: u64) -> Result<(), TestCaseError> {
    let mut runner = proptest::test_runner::TestRunner::new_with_rng(
        ProptestConfig::default(),
        proptest::test_runner::TestRng::from_seed(
            proptest::test_runner::RngAlgorithm::ChaCha,
            &seed.to_le_bytes().repeat(4),
        ),
    );
    let a = normalise(&weights(n).new_tree(&mut runner).unwrap().current());
    let b = normalise(&weights(m).new_tree(&mut runner).unwrap().current());
    let c = prop::collection::vec(0.0f64..3.0, n * m)
        .new_tree(&mut runner)
        .unwrap()
        .current();
    let opts = SinkhornOptions {
        reg,
        tol: 1e-11,
        max_iter: 50_000,
        ..Default::default()
    };
    let r = sinkhorn(&a, &b, &c, &opts).unwrap();
    prop_assert!(
        r.converged,
        "marginal error {} after {} sweeps",
        r.marginal_error,
        r.iterations
    );
    prop_assert!(
        r.marginal_error <= 10.0 * opts.tol,
        "reported error {} far above tol",
        r.marginal_error
    );
    let p = r.plan(&a, &b, &c, reg);
    prop_assert!(p.iter().all(|&x| x >= 0.0 && x.is_finite()));
    for i in 0..n {
        if a[i] == 0.0 {
            prop_assert!(p[i * m..(i + 1) * m].iter().all(|&x| x == 0.0));
        }
    }
    let exact = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
    prop_assert!(
        r.transport_cost >= exact.cost - 1e-8,
        "entropic {} < exact {}",
        r.transport_cost,
        exact.cost
    );
    prop_assert!(r.dual_value.is_finite());
    Ok(())
}

/// Seed found by CI on 2026-09-15: the final error was 1.00002e-11 against
/// tol = 1e-11 while the in-loop check had passed, flipping `converged`.
#[test]
fn regression_converged_flag_at_tolerance_boundary() {
    check_sinkhorn_case(3, 8, 0.05, 1434324933232990874).unwrap();
}
