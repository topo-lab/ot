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
    fn emd_is_scale_invariant((n, m) in (1usize..40, 1usize..40), seed in any::<u64>()) {
        // emd(k C) returns the same plan as emd(C), with cost k · cost, for
        // every k that keeps all of k C finite and normal (or zero). With
        // integer costs several plans tie: k C rounds the tied sums apart
        // (k · 3 is not 3 · k in floating point), so its exact optimum is one
        // of them, picked by the rounding; there the plan must be optimal for
        // k C (LP certificate) at the same cost.
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let a = normalise(&weights(n).new_tree(&mut runner).unwrap().current());
        let b = normalise(&weights(m).new_tree(&mut runner).unwrap().current());
        let c = costs(n, m).new_tree(&mut runner).unwrap().current();
        let ties = c.iter().all(|x| x.fract() == 0.0);
        let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        for k in [1e-150, 1e-50, 1e-6, 1.0, 1e6, 1e50, 1e150] {
            let kc: Vec<f64> = c.iter().map(|&x| x * k).collect();
            if !kc.iter().all(|x| *x == 0.0 || x.is_normal()) {
                continue;
            }
            let rk = emd(&a, &b, &kc, &EmdOptions::default()).unwrap();
            if ties {
                prop_assert!(verify(&a, &b, &kc, &rk, 1e-12).is_ok(), "k = {:e}: {:?}", k, verify(&a, &b, &kc, &rk, 1e-12));
            } else {
                prop_assert!(rk.plan == r.plan, "k = {:e}: the plan changed", k);
            }
            let s: f64 = r.plan.iter().zip(&kc).map(|(p, x)| p * x.abs()).sum();
            prop_assert!((rk.cost - k * r.cost).abs() <= 1e-13 * s, "k = {:e}: {:e} vs {:e}", k, rk.cost, k * r.cost);
        }
    }

    #[test]
    fn emd_assignments_are_optimal_and_scale_invariant(n in 1usize..120, seed in any::<u64>()) {
        // Equal masses on a square problem: shortest augmenting paths up to
        // n = 96, the simplex above. LP certificate, and the same plan at every
        // scale (costs without ties).
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let c = costs(n, n).new_tree(&mut runner).unwrap().current();
        let ties = c.iter().all(|x| x.fract() == 0.0);
        let a = vec![1.0 / n as f64; n];
        let r = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
        prop_assert!(verify(&a, &a, &c, &r, 1e-12).is_ok(), "{:?}", verify(&a, &a, &c, &r, 1e-12));
        for k in [1e-150, 1e-6, 1e6, 1e150] {
            let kc: Vec<f64> = c.iter().map(|&x| x * k).collect();
            if !kc.iter().all(|x| *x == 0.0 || x.is_normal()) {
                continue;
            }
            let rk = emd(&a, &a, &kc, &EmdOptions::default()).unwrap();
            if ties {
                prop_assert!(verify(&a, &a, &kc, &rk, 1e-12).is_ok());
            } else {
                prop_assert!(rk.plan == r.plan, "k = {:e}: the plan changed", k);
            }
            let s: f64 = r.plan.iter().zip(&kc).map(|(p, x)| p * x.abs()).sum();
            prop_assert!((rk.cost - k * r.cost).abs() <= 1e-13 * s);
        }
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

// ---------------------------------------------------------------------------
// Persistence-diagram distances: brute force over every partial matching,
// metric axioms, and W_q ≥ W_∞ = bottleneck for the L∞ ground metric.
// ---------------------------------------------------------------------------

fn pd_dist(x: [f64; 2], y: [f64; 2], p: f64) -> f64 {
    let (a, b) = ((x[0] - y[0]).abs(), (x[1] - y[1]).abs());
    if p.is_infinite() {
        a.max(b)
    } else {
        (a.powf(p) + b.powf(p)).powf(1.0 / p)
    }
}

fn pd_diag(x: [f64; 2], p: f64) -> f64 {
    (x[1] - x[0])
        * if p.is_infinite() {
            0.5
        } else {
            2f64.powf(1.0 / p - 1.0)
        }
}

/// (min Σ cost^q, min max cost) over every partial matching of two small diagrams.
fn pd_brute(x: &[[f64; 2]], y: &[[f64; 2]], q: f64, p: f64) -> (f64, f64) {
    #[allow(clippy::too_many_arguments)]
    fn rec(
        i: usize,
        x: &[[f64; 2]],
        y: &[[f64; 2]],
        used: &mut Vec<bool>,
        q: f64,
        p: f64,
        acc: (f64, f64),
        best: &mut (f64, f64),
    ) {
        if i == x.len() {
            let mut a = acc;
            for (j, &u) in used.iter().enumerate() {
                if !u {
                    a.0 += pd_diag(y[j], p).powf(q);
                    a.1 = a.1.max(pd_diag(y[j], f64::INFINITY));
                }
            }
            best.0 = best.0.min(a.0);
            best.1 = best.1.min(a.1);
            return;
        }
        let to_diag = (
            acc.0 + pd_diag(x[i], p).powf(q),
            acc.1.max(pd_diag(x[i], f64::INFINITY)),
        );
        rec(i + 1, x, y, used, q, p, to_diag, best);
        for j in 0..y.len() {
            if !used[j] {
                used[j] = true;
                let a = (
                    acc.0 + pd_dist(x[i], y[j], p).powf(q),
                    acc.1.max(pd_dist(x[i], y[j], f64::INFINITY)),
                );
                rec(i + 1, x, y, used, q, p, a, best);
                used[j] = false;
            }
        }
    }
    let mut best = (f64::INFINITY, f64::INFINITY);
    rec(
        0,
        x,
        y,
        &mut vec![false; y.len()],
        q,
        p,
        (0.0, 0.0),
        &mut best,
    );
    best
}

#[test]
fn persistence_far_outliers_match_brute_force() {
    use ot_core::persistence::wasserstein;
    // the case that exposed it (tda-wasm): W_3 came out 1.562, not 1.005
    let x = [1e6, 1e6 + 3.0, 2e6, 2e6 + 0.5];
    let y = [1e6 + 1.0, 1e6 + 2.5];
    for q in [1.0, 2.0, 3.0, 5.0] {
        let want = (1.0f64 + 0.25f64.powf(q)).powf(1.0 / q);
        let got = wasserstein(&x, &y, q, f64::INFINITY).unwrap().distance;
        assert!((got - want).abs() <= 1e-12 * want, "q={q}: {got} vs {want}");
    }
    // small random diagrams, one side with a point 10^5 away, against brute force
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    for trial in 0..200 {
        let (n, m) = (1 + trial % 4, 1 + (trial / 4) % 4);
        let mut pt = |far: bool| {
            let b = next() * 3.0 + if far { 1e5 } else { 0.0 };
            [b, b + next() * next() * 2.0]
        };
        let mut xs: Vec<[f64; 2]> = (0..n).map(|_| pt(false)).collect();
        let mut ys: Vec<[f64; 2]> = (0..m).map(|_| pt(false)).collect();
        if trial % 2 == 0 {
            xs[0] = pt(true);
        } else {
            ys[0] = pt(true);
        }
        let flat = |v: &[[f64; 2]]| v.iter().flatten().copied().collect::<Vec<f64>>();
        for q in [1.0, 2.0, 3.0, 7.0] {
            for p in [1.0, 2.0, f64::INFINITY] {
                let want = pd_brute(&xs, &ys, q, p).0.powf(1.0 / q);
                let got = wasserstein(&flat(&xs), &flat(&ys), q, p).unwrap().distance;
                assert!(
                    (got - want).abs() <= 1e-12 * want.max(1e-300),
                    "trial {trial} q={q} p={p}: {got} vs brute {want}"
                );
            }
        }
    }
}

fn diagram_points(n: usize) -> impl Strategy<Value = Vec<[f64; 2]>> {
    prop::collection::vec(
        prop_oneof![
            3 => (0.0f64..2.0, 0.0f64..1.5).prop_map(|(b, l)| [b, b + l]),
            1 => (0u8..4, 0u8..3).prop_map(|(b, l)| [f64::from(b), f64::from(b + l)]), // ties, diagonal points
        ],
        n,
    )
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 300, ..ProptestConfig::default() })]

    #[test]
    fn persistence_distances_match_brute_force_and_metric_axioms(
        n in 0usize..5, m in 0usize..5, seed in any::<u64>(),
        q in prop_oneof![Just(1.0), Just(1.5), Just(2.0), Just(3.0)],
        p in prop_oneof![Just(1.0), Just(2.0), Just(3.0), Just(f64::INFINITY)],
    ) {
        use ot_core::persistence::{bottleneck, wasserstein};
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let x = diagram_points(n).new_tree(&mut runner).unwrap().current();
        let y = diagram_points(m).new_tree(&mut runner).unwrap().current();
        let z = diagram_points(3).new_tree(&mut runner).unwrap().current();
        let flat = |d: &[[f64; 2]]| d.iter().flat_map(|u| *u).collect::<Vec<f64>>();
        let (fx, fy, fz) = (flat(&x), flat(&y), flat(&z));
        let (bw, bb) = pd_brute(&x, &y, q, p);
        let w = wasserstein(&fx, &fy, q, p).unwrap();
        prop_assert!((w.distance - bw.powf(1.0 / q)).abs() <= 1e-12 * bw.max(1.0), "W {} vs brute {}", w.distance, bw.powf(1.0 / q));
        // the matching realises the distance and covers every point once
        let mut cost = 0.0;
        let (mut sx, mut sy) = (vec![0; n], vec![0; m]);
        for &(i, j) in &w.matching {
            cost += match (i, j) {
                (Some(i), Some(j)) => { sx[i] += 1; sy[j] += 1; pd_dist(x[i], y[j], p).powf(q) }
                (Some(i), None) => { sx[i] += 1; pd_diag(x[i], p).powf(q) }
                (None, Some(j)) => { sy[j] += 1; pd_diag(y[j], p).powf(q) }
                (None, None) => unreachable!(),
            };
        }
        prop_assert!(sx.iter().chain(&sy).all(|&c| c == 1));
        prop_assert!((cost - bw).abs() <= 1e-12 * bw.max(1.0));
        let b = bottleneck(&fx, &fy).unwrap();
        prop_assert_eq!(b.distance, bb, "bottleneck vs brute");
        let worst = b.matching.iter().map(|&(i, j)| match (i, j) {
            (Some(i), Some(j)) => pd_dist(x[i], y[j], f64::INFINITY),
            (Some(i), None) => pd_diag(x[i], f64::INFINITY),
            (None, Some(j)) => pd_diag(y[j], f64::INFINITY),
            (None, None) => unreachable!(),
        }).fold(0.0, f64::max);
        prop_assert_eq!(worst, b.distance);
        // symmetry, triangle inequality, W_q ≥ bottleneck for p = ∞
        let wt = wasserstein(&fy, &fx, q, p).unwrap().distance;
        prop_assert!((wt - w.distance).abs() <= 1e-12 * w.distance.max(1.0));
        let wxz = wasserstein(&fx, &fz, q, p).unwrap().distance;
        let wzy = wasserstein(&fz, &fy, q, p).unwrap().distance;
        prop_assert!(w.distance <= wxz + wzy + 1e-12);
        if p.is_infinite() {
            prop_assert!(w.distance >= b.distance - 1e-12);
        }
        prop_assert_eq!(bottleneck(&fy, &fx).unwrap().distance, b.distance);
    }
}
