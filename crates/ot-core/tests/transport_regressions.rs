use ot_core::barycenter::{barycenter, BarycenterOptions};
use ot_core::certificate::verify;
use ot_core::emd::{emd, EmdOptions, EmdResult};
use ot_core::one_d::{sliced_wasserstein, wasserstein_1d};
use ot_core::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use ot_core::OtError;

#[test]
fn small_residual_mass_keeps_its_transport_cost() {
    // For two shared support points, the monotone coupling moves exactly the
    // difference in the first masses across the gap. Binary powers make this
    // independent closed-form expectation exactly representable in f64.
    let gap = 2.0_f64.powi(20);
    for exponent in [30, 36, 42, 50] {
        let delta = 2.0_f64.powi(-exponent);
        let a = [0.5, 0.5];
        let b = [0.5 - delta, 0.5 + delta];
        for p in [1.0, 2.0, 3.0] {
            let expected = delta * gap.powf(p);
            assert_eq!(
                wasserstein_1d(&[0.0, gap], &[0.0, gap], &a, &b, p).unwrap(),
                expected
            );
            assert_eq!(
                wasserstein_1d(&[0.0, gap], &[0.0, gap], &b, &a, p).unwrap(),
                expected
            );
            // Sorting, zero-mass atoms and normalization must retain the same
            // small transported mass.
            assert_eq!(
                wasserstein_1d(
                    &[gap, -gap, 0.0],
                    &[gap, 0.0],
                    &[1.0, 0.0, 1.0],
                    &[2.0 * b[1], 2.0 * b[0]],
                    p
                )
                .unwrap(),
                expected
            );
        }
        assert_eq!(
            sliced_wasserstein(&[0.0, gap], &[0.0, gap], 1, &a, &b, &[1.0], 2.0).unwrap(),
            (delta * gap * gap).sqrt()
        );
    }
}

#[test]
fn emd_certificate_rejects_infeasible_input_masses_before_rescaling() {
    let r = EmdResult {
        plan: vec![1.0],
        cost: 0.0,
        u: vec![0.0],
        v: vec![0.0],
        pivots: 0,
    };
    for target in [2.0, 1e-100] {
        for tol in [1e-9, 10.0] {
            assert!(verify(&[1.0], &[target], &[0.0], &r, tol)
                .unwrap_err()
                .to_string()
                .starts_with("balanced OT needs equal mass"));
        }
        assert!(matches!(
            emd(&[1.0], &[target], &[0.0], &EmdOptions::default()),
            Err(OtError::MassMismatch { .. })
        ));
    }
    // Preserve the documented small-roundoff correction in the solver.
    assert_eq!(verify(&[1.0], &[1.0 + 1e-12], &[0.0], &r, 1e-9), Ok(()));
}

#[test]
fn one_d_rejects_unsupported_exponents_and_unrepresentable_costs() {
    for p in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            wasserstein_1d(&[0.0], &[2.0], &[1.0], &[1.0], p),
            Err(OtError::InvalidParameter("p", _))
        ));
        assert!(matches!(
            sliced_wasserstein(&[0.0], &[2.0], 1, &[1.0], &[1.0], &[1.0], p),
            Err(OtError::InvalidParameter("p", _))
        ));
    }
    assert_eq!(
        wasserstein_1d(&[0.0], &[1e308], &[1.0], &[1.0], 2.0),
        Err(OtError::InvalidCost)
    );
    assert_eq!(
        sliced_wasserstein(&[0.0], &[1e308], 1, &[1.0], &[1.0], &[1.0], 2.0),
        Err(OtError::InvalidCost)
    );
    // Averaging finite costs must not overflow at the intermediate sum.
    assert_eq!(
        sliced_wasserstein(&[0.0], &[1e154], 1, &[1.0], &[1.0], &[1.0, 1.0], 2.0),
        Ok(1e154)
    );
}

#[test]
fn a_zero_weight_against_a_weight_above_one_keeps_the_unbalanced_statistics_finite() {
    // The kernel entry between the zero-weight source and the target of
    // weight 2 saturates at f64::MAX; the plan statistics multiplied it by
    // the target's 2 · v and the zero row weight, 0 · ∞ = NaN.
    let opts = UnbalancedOptions {
        reg: 1.0,
        reg_m: 1.0,
        ..Default::default()
    };
    let r =
        sinkhorn_unbalanced(&[1.0, 0.0], &[0.0, 2.0], &[0.0, 5000.0, 5000.0, 0.0], &opts).unwrap();
    assert!(r.converged);
    assert_eq!((r.transport_cost, r.mass), (0.0, 0.0));
    let alone = sinkhorn_unbalanced(&[1.0], &[2.0], &[5000.0], &opts).unwrap();
    assert_eq!((alone.transport_cost, alone.mass), (0.0, 0.0));
    let r = sinkhorn_unbalanced(
        &[0.0, 3.0],
        &[4.0, 8.0],
        &[61087.0, 0.1123, 0.0102, 8.67],
        &UnbalancedOptions {
            reg: 3e-4,
            reg_m: 2e-3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.transport_cost.is_finite() && r.mass.is_finite() && r.mass > 0.0);
    // the plan of a zero-weight point is 0 where its kernel overflows
    assert!(r
        .plan(
            &[0.0, 3.0],
            &[4.0, 8.0],
            &[61087.0, 0.1123, 0.0102, 8.67],
            3e-4
        )
        .iter()
        .all(|x| x.is_finite()));
}

#[test]
fn barycenters_with_zero_or_tiny_weights_and_zero_mass_bins_converge() {
    // Points 0, 26.6 and -1 on the line: the first histogram's middle bin is
    // empty and e^{-707.56} away from its mass, so a column sum of its
    // coupling is subnormal and v = p / t overflowed; +∞ then reached the
    // potentials and every later iteration was NaN.
    let x: [f64; 3] = [0.0, 26.6, -1.0];
    let c: Vec<f64> = (0..9).map(|e| (x[e / 3] - x[e % 3]).powi(2)).collect();
    let h = [0.01, 0.0, 0.99, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
    let opts = BarycenterOptions {
        reg: 1.0,
        ..Default::default()
    };
    for w in [[0.0, 1.0], [1e-3, 1.0]] {
        let r = barycenter(&h, 3, &c, &w, &opts).unwrap();
        assert!(r.converged && r.residual <= 1e-10, "{w:?}: {r:?}");
    }
    // a zero-mass row whose kernel sum overflows: its error is 0, not 0 · ∞
    let r = barycenter(
        &[1.0, 0.0],
        2,
        &[0.0, 0.0, -1000.0, -1000.0],
        &[1.0],
        &BarycenterOptions {
            reg: 1.0,
            max_iter: 100,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged && r.residual == 0.0, "{r:?}");
}

#[test]
fn an_unbalanced_scaling_that_overflows_takes_the_log_domain_step() {
    // C/ε ≈ 5e5 with ρ ≫ ε: the optimal mass is about e^{−C/(2ρ)}. A kernel
    // sweep produced v = ∞ (and a subnormal u), its absorption made g = ∞,
    // and the next sweep's NaN residual passed for convergence: f, g, cost
    // and mass were NaN with converged true.
    let run = |max_iter| {
        sinkhorn_unbalanced(
            &[11.78390195703716],
            &[1.0],
            &[180669.9694134295],
            &UnbalancedOptions {
                reg: 0.3816444656644538,
                reg_m: 236.34854730396515,
                epsilon_scaling: None,
                max_iter,
                ..Default::default()
            },
        )
        .unwrap()
    };
    for max_iter in [21, 22, 30, 300] {
        let r = run(max_iter);
        assert!(
            [r.transport_cost, r.mass, r.f[0], r.g[0]]
                .iter()
                .all(|x| x.is_finite()),
            "maxIter {max_iter}: {r:?}"
        );
        assert!(!r.converged, "maxIter {max_iter}");
    }
    let r = run(10000);
    assert!(r.converged && r.mass > 0.0 && r.mass < 1e-160, "{r:?}");
    assert!(r.f[0].is_finite() && r.g[0].is_finite());
    // a column scaling that overflows (2 × 3, costs ~1e2, ε ~1e-3): NaN with
    // converged true after 30 sweeps before
    let a = [0.012862394905986308, 0.01822006723462438];
    let b = [0.7153435761277063, 1.866537923749373, 2.912240369353688];
    let c = [
        233.00969088450074,
        691.7874964419752,
        818.583051674068,
        190.15575083903968,
        237.23332537338138,
        36.98510047979653,
    ];
    let opts = |max_iter| UnbalancedOptions {
        reg: 0.0009481810182334414,
        reg_m: 0.5599520788906398,
        epsilon_scaling: None,
        max_iter,
        ..Default::default()
    };
    let short = sinkhorn_unbalanced(&a, &b, &c, &opts(60)).unwrap();
    assert!(short.transport_cost.is_finite() && short.mass.is_finite() && !short.converged);
    let full = sinkhorn_unbalanced(&a, &b, &c, &opts(10000)).unwrap();
    assert!(full.converged, "{full:?}");
    assert!(full
        .f
        .iter()
        .chain(&full.g)
        .chain([&full.transport_cost, &full.mass])
        .all(|x| x.is_finite()));
}

#[test]
fn a_histogram_of_weight_zero_changes_nothing() {
    // It used to change the over-relaxation decisions and enter the residual:
    // the barycenter took more iterations and differed in its last bits.
    let n = 12;
    let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let c: Vec<f64> = (0..n * n).map(|e| (x[e / n] - x[e % n]).powi(2)).collect();
    let bump = |c0: f64, w: f64| {
        let h: Vec<f64> = x
            .iter()
            .map(|&t| (-(t - c0).powi(2) / w).exp() + 1e-3)
            .collect();
        let s: f64 = h.iter().sum();
        h.into_iter().map(|v| v / s).collect::<Vec<f64>>()
    };
    let (h0, h1, h2) = (bump(0.05, 0.001), bump(0.4, 0.01), bump(0.6, 0.01));
    let three = [h0, h1.clone(), h2.clone()].concat();
    let two = [h1, h2].concat();
    for debiased in [false, true] {
        for (reg, max_iter) in [(0.003, 10000), (0.03, 10000), (0.003, 5)] {
            // (a budget of 5 ends unconverged, where the last iterate's residual is computed)
            let opts = BarycenterOptions {
                reg,
                max_iter,
                debiased,
                ..Default::default()
            };
            let with = barycenter(&three, n, &c, &[0.0, 0.5, 0.5], &opts).unwrap();
            let without = barycenter(&two, n, &c, &[0.5, 0.5], &opts).unwrap();
            let bits = |r: &ot_core::barycenter::BarycenterResult| {
                let mut v: Vec<u64> = r.barycenter.iter().map(|x| x.to_bits()).collect();
                v.extend([
                    r.change.to_bits(),
                    r.residual.to_bits(),
                    r.iterations as u64,
                ]);
                v
            };
            assert_eq!(
                bits(&with),
                bits(&without),
                "reg {reg}, debiased {debiased}"
            );
        }
    }
}
