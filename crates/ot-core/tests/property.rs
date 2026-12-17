//! Property-based tests (proptest). The oracles are mathematical invariants,
//! not another implementation: LP duality for the exact solver, marginal
//! feasibility and the primal bound for Sinkhorn, the optimality conditions
//! and derived mass bounds for unbalanced OT, closed forms for 1-D. Every
//! assertion is a theorem for every input the strategies generate: an
//! iterative solve may stop on its iteration budget, and then only what holds
//! for any iterate is checked.

use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::TestCaseError;
use topolab_ot::certificate::verify;
use topolab_ot::cost::{pairwise, Metric};
use topolab_ot::emd::{emd, EmdOptions};
use topolab_ot::one_d::{sliced_wasserstein, wasserstein_1d};
use topolab_ot::sinkhorn::{
    sinkhorn, sinkhorn_divergence, sinkhorn_divergence_dual, symmetric_sinkhorn, SinkhornOptions,
};
use topolab_ot::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};

/// Cases per property: `default`, or `PROPTEST_CASES` when it is set (an
/// explicit `cases` in a config would otherwise ignore the variable).
fn cases(default: u32) -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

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
    #![proptest_config(ProptestConfig { cases: cases(400), ..ProptestConfig::default() })]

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
        // Feydy, Séjourné, Vialard, Amari, Trouvé, Peyré 2019 (AISTATS), Theorem 1:
        // with OT_ε the regularised optimum (the dual value) and a positive
        // universal kernel e^{−C/ε} (Gaussian here: squared Euclidean cost),
        // S_ε(α, β) = OT_ε(α, β) − ½ OT_ε(α, α) − ½ OT_ε(β, β) ≥ 0. A statement
        // about optima, checked when the three solves converged (the dual value of
        // a converged solve errs by ~ε · 1e-11). The transport-cost form has no
        // such theorem; both forms vanish on the diagonal.
        let xy = sinkhorn(&a, &b, &cxy, &opts).unwrap();
        let xx = symmetric_sinkhorn(&a, &cxx, &opts).unwrap();
        let yy = symmetric_sinkhorn(&b, &cyy, &opts).unwrap();
        let s = sinkhorn_divergence_dual(&a, &b, &cxy, &cxx, &cyy, &opts).unwrap();
        prop_assert_eq!(s, xy.dual_value - 0.5 * (xx.dual_value + yy.dual_value));
        if xy.converged && xx.converged && yy.converged {
            prop_assert!(s >= -1e-9, "S={s} a={a:?} b={b:?} x={x:?} y={y:?}");
        }
        let (s0, _, _, _) = sinkhorn_divergence(&a, &a, &cxx, &cxx, &cxx, &opts).unwrap();
        prop_assert!(s0.abs() <= 1e-12, "S(a,a)={s0} a={a:?} x={x:?}");
        let s0 = sinkhorn_divergence_dual(&a, &a, &cxx, &cxx, &cxx, &opts).unwrap();
        prop_assert!(s0.abs() <= 1e-12, "dual S(a,a)={s0} a={a:?} x={x:?}");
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
        // the W_p ground cost |x − y|^p: the p-th power of the Minkowski distance
        let c: Vec<f64> = pairwise(&x, &y, 1, Metric::Minkowski(p)).unwrap().iter().map(|v| v.powf(p)).collect();
        let exact = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        prop_assert!((w - exact.cost).abs() < 1e-9, "1-D {w} vs simplex {}", exact.cost);
        // translation invariance of W_p^p is false in general, but W(x,x)=0
        prop_assert!(wasserstein_1d(&x, &x, &a, &a, p).unwrap().abs() < 1e-12);
        // sliced with the single direction e_1 in 1-D equals W_p
        let s = sliced_wasserstein(&x, &y, 1, &a, &b, &[1.0], p).unwrap();
        prop_assert!((s - w.powf(1.0 / p)).abs() < 1e-9);
    }

    #[test]
    fn unbalanced_plan_meets_the_optimality_conditions(n in 1usize..7, m in 1usize..7, rho in prop_oneof![Just(0.01), Just(1.0), Just(100.0)], seed in any::<u64>()) {
        check_unbalanced_case(n, m, rho, seed)?;
    }
}

/// Body of the Sinkhorn property, callable with a fixed seed for regressions.
///
/// Every assertion holds for any input. The solve may stop on its iteration
/// budget: the Sinkhorn map contracts at worst by `tanh²(Δ/4)` per sweep, `Δ`
/// the largest `(C_il + C_kj − C_ij − C_kl)/ε` (Franklin & Lorenz 1989, *On
/// the scaling of multidimensional matrices*, LAA 114), which can be
/// `1 − 10⁻¹¹` at ε = 0.05 with costs up to 3. Then the statements that hold
/// for any plan are checked: the reported numbers are the plan's, and
/// `EMD(a, b) ≤ ⟨P, C⟩ + δ max C` with `δ = ‖P1 − a‖₁ + ‖Pᵀ1 − b‖₁` (scale the
/// rows of `P`, then its columns, down to `a` and `b`, which only lowers the
/// cost since `C ≥ 0`; the mass `μ ≤ δ` still missing goes to the outer product
/// of the deficits over `μ`, which costs at most `μ max C`).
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
    let p = r.plan(&a, &b, &c, reg).unwrap();
    prop_assert!(p.iter().all(|&x| x >= 0.0 && x.is_finite()));
    for i in 0..n {
        if a[i] == 0.0 {
            prop_assert!(p[i * m..(i + 1) * m].iter().all(|&x| x == 0.0));
        }
    }
    // the reported error and cost are those of the plan the potentials define
    let (rows, cols) = marginals(&p, n, m);
    let err: f64 = rows.iter().zip(&a).map(|(r, a)| (r - a).abs()).sum::<f64>()
        + cols.iter().zip(&b).map(|(c, b)| (c - b).abs()).sum::<f64>();
    prop_assert!(
        (err - r.marginal_error).abs() <= 1e-13 + 1e-9 * err,
        "reported error {} for a plan with {err}",
        r.marginal_error
    );
    let tc: f64 = p.iter().zip(&c).map(|(p, c)| p * c).sum();
    prop_assert!((tc - r.transport_cost).abs() <= 1e-13 * (1.0 + tc));
    let exact = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
    let cmax = c.iter().fold(0.0, |x: f64, &y| x.max(y));
    prop_assert!(
        exact.cost <= r.transport_cost + r.marginal_error * cmax + 1e-12,
        "entropic {} + error {} · {cmax} < exact {}",
        r.transport_cost,
        r.marginal_error,
        exact.cost
    );
    if r.converged {
        prop_assert!(
            r.marginal_error <= 10.0 * opts.tol,
            "reported error {} far above tol",
            r.marginal_error
        );
    } else {
        // not converged: the budget was spent, nothing stopped the solve early
        prop_assert!(
            r.iterations >= opts.max_iter,
            "stopped after {} sweeps",
            r.iterations
        );
    }
    prop_assert!(r.dual_value.is_finite());
    Ok(())
}

/// Row and column sums of an n×m plan.
fn marginals(p: &[f64], n: usize, m: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut rows, mut cols) = (vec![0.0; n], vec![0.0; m]);
    for i in 0..n {
        for j in 0..m {
            rows[i] += p[i * m + j];
            cols[j] += p[i * m + j];
        }
    }
    (rows, cols)
}

/// Body of the unbalanced property, callable with a fixed seed for regressions.
///
/// The problem (`topolab_ot::unbalanced`; Chizat, Peyré, Schmitzer, Vialard 2018,
/// *Scaling algorithms for unbalanced optimal transport problems*, Math. Comp.
/// 87, with KL marginal penalties) is
///
/// `F(P) = ⟨C, P⟩ + ε KL(P | a ⊗ b) + ρ KL(P1 | a) + ρ KL(Pᵀ1 | b)`,
/// `KL(x | y) = Σ x ln(x/y) − x + y`,
///
/// strictly convex on the support of `a ⊗ b`, with
/// `∂F/∂P_ij = C_ij + ε ln(P_ij/a_i b_j) + ρ ln(r_i/a_i) + ρ ln(c_j/b_j)`
/// (`r = P1`, `c = Pᵀ1`). For the solver's plan `P_ij = a_i b_j e^{(f_i + g_j −
/// C_ij)/ε}` this is `ρ (η_i + ζ_j)`, `η_i = ln(r_i/a_i) + f_i/ρ`,
/// `ζ_j = ln(c_j/b_j) + g_j/ρ`: the plan is the minimiser exactly when
/// `r = a e^{−f/ρ}` and `c = b e^{−g/ρ}`. The solver stops when one damped,
/// possibly over-relaxed sweep moves no potential by more than `tol · ε`,
/// which bounds `|η|`, `|ζ|` by `tol (3 + ε/ρ)` (the relaxed step is at most
/// 1.9 times the plain one); twice that is asserted.
///
/// **Mass.** With `M₀ = (Σa Σb)^{(ε+ρ)/(ε+2ρ)}`, `κ₀ ≤ C_ij ≤ κ₁` on the
/// support and `τ ≥ |∂F/∂P_ij|` there,
/// `M₀ e^{−(κ₁ + τ)/(ε+2ρ)} ≤ Σ P ≤ M₀ e^{−(κ₀ − τ)/(ε+2ρ)}`.
/// Upper: `d/ds F(sP)` at `s = 1` is `Σ P_ij ∂F/∂P_ij ≤ τ m` (`m = Σ P`);
/// expanded, it is `⟨C, P⟩ + ε Σ P ln(P/ab) + ρ Σ r ln(r/a) + ρ Σ c ln(c/b)`,
/// and the log-sum inequality `Σ x ln(x/y) ≥ (Σx) ln(Σx/Σy)` on each term gives
/// `κ₀ + (ε + 2ρ) ln m − (ε + ρ) ln(Σa Σb) ≤ τ`. Lower: `P_ij = a_i b_j
/// e^{(∂F/∂P_ij − C_ij)/ε} (r_i/a_i)^{−ρ/ε} (c_j/b_j)^{−ρ/ε}`; bound the first
/// exponential below by `e^{−(κ₁+τ)/ε}`, sum over `j`, solve for `r_i`, sum over
/// `i` and use Jensen, `Σ b_j (c_j/b_j)^{−ρ/ε} ≥ Σb (m/Σb)^{−ρ/ε}`. Both bounds
/// are attained by constant costs at the optimum. So the mass is not bounded
/// by `min` or `max(Σa, Σb)`: zero costs give `M₀`, above both masses when
/// `ρ ≪ ε` and both exceed 1 (the property this replaced asserted
/// `Σ P ≤ max(Σa, Σb)` and failed on such a case).
fn check_unbalanced_case(n: usize, m: usize, rho: f64, seed: u64) -> Result<(), TestCaseError> {
    let mut runner = proptest::test_runner::TestRunner::new_with_rng(
        ProptestConfig::default(),
        proptest::test_runner::TestRng::from_seed(
            proptest::test_runner::RngAlgorithm::ChaCha,
            &seed.to_le_bytes().repeat(4),
        ),
    );
    let a = weights(n).new_tree(&mut runner).unwrap().current();
    let b: Vec<f64> = weights(m)
        .new_tree(&mut runner)
        .unwrap()
        .current()
        .iter()
        .map(|x| x * 3.0)
        .collect();
    let c = prop::collection::vec(0.0f64..2.0, n * m)
        .new_tree(&mut runner)
        .unwrap()
        .current();
    let (eps, tol) = (0.1, 1e-12);
    let opts = UnbalancedOptions {
        reg: eps,
        reg_m: rho,
        tol,
        ..Default::default()
    };
    let r = sinkhorn_unbalanced(&a, &b, &c, &opts).unwrap();
    let p = r.plan(&a, &b, &c, eps).unwrap();
    prop_assert!(p.iter().all(|&x| x >= 0.0 && x.is_finite()));
    let mass: f64 = p.iter().sum();
    prop_assert!(
        (mass - r.mass).abs() <= 1e-12 * mass,
        "reported mass {} for {mass}",
        r.mass
    );
    let tc: f64 = p.iter().zip(&c).map(|(p, c)| p * c).sum();
    prop_assert!((tc - r.transport_cost).abs() <= 1e-12 * (1.0 + tc));
    prop_assert!(r.transport_cost >= 0.0);
    if !r.converged {
        prop_assert!(
            r.iterations >= opts.max_iter,
            "stopped after {} sweeps",
            r.iterations
        );
        return Ok(());
    }
    let (rows, cols) = marginals(&p, n, m);
    let eta = (0..n)
        .filter(|&i| a[i] > 0.0)
        .map(|i| ((rows[i] / a[i]).ln() + r.f[i] / rho).abs())
        .fold(0.0, f64::max);
    let zeta = (0..m)
        .filter(|&j| b[j] > 0.0)
        .map(|j| ((cols[j] / b[j]).ln() + r.g[j] / rho).abs())
        .fold(0.0, f64::max);
    let bound = 2.0 * tol * (3.0 + eps / rho) + 1e-13;
    prop_assert!(
        eta <= bound && zeta <= bound,
        "optimality residuals {eta:e}, {zeta:e} > {bound:e}"
    );
    let (sa, sb) = (a.iter().sum::<f64>(), b.iter().sum::<f64>());
    let support = |e: &usize| a[e / m] > 0.0 && b[e % m] > 0.0;
    let k0 = (0..n * m)
        .filter(support)
        .map(|e| c[e])
        .fold(f64::INFINITY, f64::min);
    let k1 = (0..n * m).filter(support).map(|e| c[e]).fold(0.0, f64::max);
    let tau = rho * (eta + zeta);
    let m0 = (sa * sb).powf((eps + rho) / (eps + 2.0 * rho));
    let lo = m0 * (-(k1 + tau) / (eps + 2.0 * rho)).exp();
    let hi = m0 * (-(k0 - tau) / (eps + 2.0 * rho)).exp();
    prop_assert!(
        lo * (1.0 - 1e-12) <= mass && mass <= hi * (1.0 + 1e-12),
        "mass {mass} outside [{lo}, {hi}] (Σa {sa}, Σb {sb}, C in [{k0}, {k1}])"
    );
    Ok(())
}

/// Seed found by CI on 2026-09-15: the final error was 1.00002e-11 against
/// tol = 1e-11 while the in-loop check had passed, flipping `converged`.
#[test]
fn regression_converged_flag_at_tolerance_boundary() {
    check_sinkhorn_case(3, 8, 0.05, 1434324933232990874).unwrap();
}

/// Seed found on 2026-10-05 (n = m = 4, ε = 0.05, costs up to 2.6, one target
/// mass 0): `Δ = 53`, so a sweep contracts by at worst `1 − 1.2e-11`; after
/// the 50 000 sweeps of the budget the L¹ marginal error is 1.3e-8 (plain
/// sweeps: 2.0e-5; POT's `ot.sinkhorn`: 2.4e-5, and 1.2e-10 after 500 000).
/// The property used to require convergence and failed here.
#[test]
fn regression_sinkhorn_budget_spent_on_an_ill_conditioned_problem() {
    check_sinkhorn_case(4, 4, 0.05, 7885466844562863041).unwrap();
}

/// Seed found by CI on 2026-10-05: ρ = 0.01 against ε = 0.1, costs 0.016 and
/// 0.065, Σa = 1.78, Σb = 1.60. The optimal mass is 1.918, above both, so the
/// property it broke (`Σ P ≤ max(Σa, Σb)`) was false. With one column the
/// optimum is explicit: stationarity gives `P_i = a_i [b e^{−C_i/ε}]^{ε/(ε+ρ)}
/// (s/b)^{−ρ/(ε+ρ)}`, and summing over `i`, `s = [b Σ_i a_i e^{−C_i/(ε+ρ)}]^{(ε+ρ)/(ε+2ρ)}`.
/// POT's `sinkhorn_unbalanced` (same reference `a bᵀ`) and a 50-digit Newton
/// solve of `F` give the same mass, 1.917726280025783942; so did the solver at
/// e10e65f and on main (175a977).
#[test]
fn regression_unbalanced_mass_above_both_marginals() {
    check_unbalanced_case(2, 1, 0.01, 460523800180694701).unwrap();
    let a = [0.9311886767073474, 0.8507610497501902];
    let (b, c) = (
        1.5974485995094825,
        [0.016233240337295847, 0.06520978834469414],
    );
    let (eps, rho) = (0.1, 0.01);
    let opts = UnbalancedOptions {
        reg: eps,
        reg_m: rho,
        tol: 1e-12,
        ..Default::default()
    };
    let r = sinkhorn_unbalanced(&a, &[b], &c, &opts).unwrap();
    let s = (b * (a[0] * (-c[0] / (eps + rho)).exp() + a[1] * (-c[1] / (eps + rho)).exp()))
        .powf((eps + rho) / (eps + 2.0 * rho));
    assert!((r.mass - s).abs() <= 1e-14 * s, "{} vs {s}", r.mass);
    assert!((r.mass - 1.917_726_280_025_784).abs() <= 1e-14);
    assert!(r.mass > (a[0] + a[1]).max(b));
}

/// Constant costs attain both mass bounds of [`check_unbalanced_case`]:
/// the optimum is then `t a ⊗ b` with `(ε + 2ρ) ln t = −ρ ln(Σa Σb) − κ`, so
/// `Σ P = (Σa Σb)^{(ε+ρ)/(ε+2ρ)} e^{−κ/(ε+2ρ)}`.
#[test]
fn unbalanced_mass_with_constant_costs_is_the_closed_form() {
    let (a, b) = ([0.3, 0.9, 0.0, 0.45], [1.2, 0.4, 2.1]);
    let (sa, sb) = (a.iter().sum::<f64>(), b.iter().sum::<f64>());
    for (eps, rho, kappa) in [
        (0.1, 0.01, 0.0),
        (0.1, 1.0, 0.5),
        (0.5, 100.0, 1.0),
        (0.05, 0.2, 0.3),
    ] {
        let opts = UnbalancedOptions {
            reg: eps,
            reg_m: rho,
            tol: 1e-12,
            ..Default::default()
        };
        let r = sinkhorn_unbalanced(&a, &b, &[kappa; 12], &opts).unwrap();
        let want =
            (sa * sb).powf((eps + rho) / (eps + 2.0 * rho)) * (-kappa / (eps + 2.0 * rho)).exp();
        assert!(
            r.converged && (r.mass - want).abs() <= 1e-11 * want,
            "ε {eps} ρ {rho} κ {kappa}: {} vs {want}",
            r.mass
        );
    }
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
    use topolab_ot::persistence::wasserstein;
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
    #![proptest_config(ProptestConfig { cases: cases(300), ..ProptestConfig::default() })]

    #[test]
    fn persistence_distances_match_brute_force_and_metric_axioms(
        n in 0usize..5, m in 0usize..5, seed in any::<u64>(),
        q in prop_oneof![Just(1.0), Just(1.5), Just(2.0), Just(3.0)],
        p in prop_oneof![Just(1.0), Just(2.0), Just(3.0), Just(f64::INFINITY)],
    ) {
        use topolab_ot::persistence::{bottleneck, wasserstein};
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

const SAFE: i64 = (1 << 53) - 1;

proptest! {
    #![proptest_config(ProptestConfig { cases: cases(300), ..ProptestConfig::default() })]

    /// Directions have unit norm; a seed and the seed plus 2³² give the same
    /// stream (JavaScript's `seed >>> 0`); filling in pieces changes nothing.
    #[test]
    fn directions_are_unit_and_depend_on_the_seed_mod_2_32(
        count in 1usize..120, d in 1usize..24, seed in -SAFE..=SAFE, cut in 0usize..120,
    ) {
        use topolab_ot::directions::{random_directions, Directions};
        let v = random_directions(count, d, seed).unwrap();
        prop_assert_eq!(v.len(), count * d);
        for row in v.chunks_exact(d) {
            let n2: f64 = row.iter().map(|x| x * x).sum();
            prop_assert!((n2 - 1.0).abs() <= 4.0 * f64::EPSILON * d as f64, "|row|² = {}", n2);
        }
        let shifted = if seed > SAFE - (1 << 32) { seed - (1 << 32) } else { seed + (1 << 32) };
        let w = random_directions(count, d, shifted).unwrap();
        prop_assert!(v.iter().zip(&w).all(|(x, y)| x.to_bits() == y.to_bits()));
        let mut stream = Directions::new(d, seed).unwrap();
        let mut pieces = vec![0.0; count * d];
        let split = cut.min(count) * d;
        let (head, tail) = pieces.split_at_mut(split);
        stream.fill(head);
        stream.fill(tail);
        prop_assert!(v.iter().zip(&pieces).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    /// An optimal result holds; moving mass around a 2 × 2 cycle onto a
    /// costlier arrangement, or raising one potential above every reduced
    /// cost of its row, breaks it (the first is a Combined complementary slackness and dual feasibility error exceeds tolerance or a cost
    /// mismatch, the second dual infeasibility).
    #[test]
    fn the_certificate_holds_for_optima_and_catches_tampering(
        (n, m) in (2usize..9, 2usize..9), seed in any::<u64>(),
    ) {
        use topolab_ot::certificate::{Rejection, Violation};
        let mut runner = proptest::test_runner::TestRunner::new_with_rng(
            ProptestConfig::default(), proptest::test_runner::TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed.to_le_bytes().repeat(4)));
        let a = normalise(&prop::collection::vec(0.05f64..1.0, n).new_tree(&mut runner).unwrap().current());
        let b = normalise(&prop::collection::vec(0.05f64..1.0, m).new_tree(&mut runner).unwrap().current());
        let c = prop::collection::vec(0.0f64..10.0, n * m).new_tree(&mut runner).unwrap().current();
        let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        prop_assert_eq!(verify(&a, &b, &c, &r, 1e-9), Ok(()));
        // u_0 above every reduced cost of row 0 by 1: every arc of row 0 is
        // violated by 1 against a tolerance of 1e-9 · |M|
        let mut bad = r.clone();
        let worst = (0..m).map(|j| c[j] - r.u[0] - r.v[j]).fold(f64::INFINITY, f64::min);
        bad.u[0] += worst.max(0.0) + 1.0;
        let e = verify(&a, &b, &c, &bad, 1e-9).unwrap_err();
        prop_assert!(matches!(e, Rejection::Violation(Violation::DualInfeasible { i: 0, .. }) | Rejection::Violation(Violation::ComplementarySlacknessAndDualFeasibility { .. })), "{}", e);
        // the reported cost off by 1 % of the cost scale
        let mut bad = r.clone();
        bad.cost += 0.1;
        let e = verify(&a, &b, &c, &bad, 1e-9).unwrap_err();
        prop_assert!(matches!(e, Rejection::Violation(Violation::CostMismatch { .. })), "{}", e);
    }
}
