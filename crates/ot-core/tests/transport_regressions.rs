use topolab_ot::barycenter::{barycenter, BarycenterOptions};
use topolab_ot::certificate::verify;
use topolab_ot::emd::{emd, EmdOptions, EmdResult};
use topolab_ot::one_d::{sliced_wasserstein, wasserstein_1d};
use topolab_ot::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use topolab_ot::OtError;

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
            Err(OtError::InvalidParameter { name: "p", .. })
        ));
        assert!(matches!(
            sliced_wasserstein(&[0.0], &[2.0], 1, &[1.0], &[1.0], &[1.0], p),
            Err(OtError::InvalidParameter { name: "p", .. })
        ));
    }
    let overflow = Err(OtError::Unrepresentable(
        "a cost |x − y|^p overflows: rescale the points or lower p",
    ));
    assert_eq!(
        wasserstein_1d(&[0.0], &[1e308], &[1.0], &[1.0], 2.0),
        overflow
    );
    assert_eq!(
        sliced_wasserstein(&[0.0], &[1e308], 1, &[1.0], &[1.0], &[1.0], 2.0),
        overflow
    );
    // a projection that overflows, of finite points
    assert_eq!(
        sliced_wasserstein(
            &[1e308, 1e308],
            &[0.0, 0.0],
            2,
            &[1.0],
            &[1.0],
            &[1.0, 1.0],
            1.0
        ),
        Err(OtError::Unrepresentable(
            "a projection of the points overflows: rescale the points or the projections"
        ))
    );
    // points that are not finite are named with their index
    assert_eq!(
        wasserstein_1d(&[0.0, f64::INFINITY], &[1.0], &[1.0, 1.0], &[1.0], 1.0)
            .unwrap_err()
            .to_string(),
        "x[1] must be finite, got inf"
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
        .unwrap()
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
            let bits = |r: &topolab_ot::barycenter::BarycenterResult| {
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

/// Unbalanced results that are not numbers, or whose potentials no longer
/// resolve ε, are never `converged`: the sweep stops moving the potentials
/// once their rounding exceeds ε (a rounding fixed point), which the
/// fixed-point test alone took for convergence. Cases from a fuzz run;
/// before the fix each returned `converged: true`.
#[test]
fn unbalanced_results_that_cannot_be_represented_do_not_converge() {
    use topolab_ot::sinkhorn::{sinkhorn, SinkhornOptions};
    let a = [
        1.604761271737516,
        0.0035926827951334415,
        79.79908278211951,
        0.0006054338861722499,
        5.023856242187321,
        0.015599958295933903,
    ];
    let b = [0.0007585093434900045, 0.8160474228207022];
    let c = [
        6.2544029159471395e-28,
        1.702335923910141e-28,
        6.474245158024132e-28,
        9.094808669760823e-28,
        3.2958354195579888e-28,
        4.911425951868296e-28,
        1.9843452284112573e-28,
        8.036000197753311e-28,
        9.20436780434102e-28,
        3.0342972651124e-28,
        3.237813566811383e-28,
        8.85337726213038e-18,
    ];
    let opts = |reg: f64| UnbalancedOptions {
        reg,
        reg_m: 1e9,
        max_iter: 69,
        ..Default::default()
    };
    // reg / max C = 1e-35 / 8.9e-18: the cost and the mass overflow
    let r = sinkhorn_unbalanced(&a, &b, &c, &opts(1e-35)).unwrap();
    assert!(!r.transport_cost.is_finite() && !r.mass.is_finite());
    assert!(!r.converged);
    // at 1e-33 both are finite, but the mass is 5e165 where the optimum's
    // is about √(Σa Σb) ≈ 8: the potentials (4e-15) do not resolve ε
    let r = sinkhorn_unbalanced(&a, &b, &c, &opts(1e-33)).unwrap();
    assert!(r.mass.is_finite() && r.mass > 1e100);
    assert!(!r.converged);
    // ρ = 1e100 with unequal masses drives the potentials to 6e26 at ε = 1e7
    let r = sinkhorn_unbalanced(
        &[
            0.0023466154793277383,
            0.007980931352358311,
            0.002132578901946545,
            0.08913594691548497,
            1.4662830298766494,
            0.0,
        ],
        &[0.0, 0.0007878235059324652, 0.0, 0.0],
        &[
            23062050342559.812,
            76502866717055.44,
            46474297065287.83,
            25663235923275.35,
            75832472182810.31,
            45534808048978.445,
            66728850360959.766,
            7.796493130736053e+23,
            17610396817326.547,
            20915532158687.71,
            20834675524383.785,
            2.5661601638421417e+23,
            7964038662612.438,
            20259212935343.383,
            34610597323626.28,
            17095570219680.666,
            75144473463296.89,
            87333588721230.62,
            22577833104878.664,
            10063506057485.938,
            13937200792133.809,
            28974024811759.59,
            26436555292457.344,
            74355486361309.89,
        ],
        &UnbalancedOptions {
            reg: 1e7,
            reg_m: 1e100,
            max_iter: 134,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!r.transport_cost.is_finite() && r.mass.is_finite());
    assert!(!r.converged);
    // a cost that overflows although the potentials are fine (⟨P, C⟩ ≈ 4e310)
    let big = [1e300; 4];
    let r = sinkhorn_unbalanced(
        &[1e10, 1e10],
        &[1e10, 1e10],
        &big,
        &UnbalancedOptions {
            reg: 1e299,
            reg_m: 1e300,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.mass.is_finite() && r.transport_cost == f64::INFINITY);
    assert!(!r.converged);
    // the balanced solver: a feasible plan whose cost overflows (2e310)
    let r = sinkhorn(
        &[1e10, 1e10],
        &[1e10, 1e10],
        &big,
        &SinkhornOptions {
            reg: 1e299,
            tol: 1e-3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.marginal_error <= 1e-3 && r.transport_cost == f64::INFINITY);
    assert!(!r.converged);
    // the same problem at an ordinary scale converges
    let r = sinkhorn_unbalanced(
        &a,
        &b,
        &c.map(|x| x * 1e17),
        &UnbalancedOptions {
            reg: 0.1,
            reg_m: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged && r.mass.is_finite());
}

#[test]
fn split_atom_preserves_measure() {
    let y = [0., 1e8];
    let b = [3., 2.];
    for (x, a) in [
        ([0., 0., 0., 1e8], [1., 1., 1., 2.]),
        ([0., 1e8, 0., 0.], [1., 2., 1., 1.]),
    ] {
        for p in [1., 2., 3.] {
            assert_eq!(wasserstein_1d(&x, &y, &a, &b, p), Ok(0.));
            assert_eq!(wasserstein_1d(&y, &x, &b, &a, p), Ok(0.));
            assert_eq!(sliced_wasserstein(&x, &y, 1, &a, &b, &[1.], p), Ok(0.));
        }
    }
}

#[test]
fn gw_cost_at_returned_plan() {
    use topolab_ot::gromov::{entropic_gromov_wasserstein, EntropicGromovWassersteinOptions};
    let d = [0., 1., 1., 0.];
    for (q, opts) in [
        (
            0.40001,
            EntropicGromovWassersteinOptions {
                tol: 1e-4,
                ..Default::default()
            },
        ),
        (0.4000000004, EntropicGromovWassersteinOptions::default()),
        (
            0.40001,
            EntropicGromovWassersteinOptions {
                max_iter: 1,
                inner_max_iter: 1,
                ..Default::default()
            },
        ),
    ] {
        let r = entropic_gromov_wasserstein(&d, &[0.4, 0.6], &d, &[q, 1. - q], &opts).unwrap();
        // On the two-point discrete metric the loss is one exactly when
        // just one of the two coordinates agrees.
        let [a, b, c, e] = r.plan[..] else {
            panic!("expected a 2 by 2 plan")
        };
        let expected = 2. * (a + e) * (b + c);
        assert!(
            r.gw_discrepancy >= 0. && (r.gw_discrepancy - expected).abs() < 1e-14,
            "{r:?} expected {expected}"
        );
    }
}

#[test]
fn reject_unequal_subnormal_totals() {
    for mass in [1., 1e-154, 1e-300, 1e-315, f64::from_bits(1)] {
        let a = [mass];
        let b = [2. * mass];
        let r = emd(&a, &a, &[1.], &EmdOptions::default()).unwrap();
        assert_eq!(r.plan, a);
        assert!(verify(&a, &a, &[1.], &r, 1e-9).is_ok());
        let verdict = verify(&a, &b, &[1.], &r, 10.);
        let solve = emd(&a, &b, &[1.], &EmdOptions::default());
        assert!(
            matches!(solve, Err(OtError::MassMismatch { .. }))
                && matches!(verdict,Err(ref e) if e.to_string().contains("equal mass")),
            "{mass}: {solve:?} {verdict:?}"
        );
    }
}

#[test]
fn euclidean_matches_scaled_norm() {
    use topolab_ot::cost::{pairwise, Metric};
    for gap in [1., 1e-154, 1e-160, 1e-200, 1e200] {
        for metric in [Metric::Euclidean, Metric::Minkowski(2.)] {
            let norm = pairwise(&[0., 0.], &[3. * gap, 4. * gap], 2, metric).unwrap()[0];
            assert!(
                (norm / gap - 5.).abs() < 2e-15,
                "{metric:?} {gap:e} {norm:e}"
            );
            assert_eq!(pairwise(&[0.], &[gap], 1, metric), Ok(vec![gap]));
        }
    }
}

#[test]
fn prepared_after_error() {
    let mut solver = topolab_ot::emd::EmdSolver::new();
    let opts = EmdOptions::default();
    let a = [0.5, 0.5];
    let costs = [0., 2., 2., 0.];
    let saved = solver.solve(&a, &a, &costs, &opts).unwrap().clone();
    assert!(matches!(
        solver.solve(&a, &[1., 1.], &costs, &opts),
        Err(OtError::MassMismatch { .. })
    ));
    let b = solver
        .solve(&[1.], &[0.25, 0.75], &[0., 4.], &opts)
        .unwrap();
    assert_eq!(b.cost, 3.);
    assert_eq!(b.mass, [0.25, 0.75]);
    let again = solver.solve(&a, &a, &costs, &opts).unwrap();
    for result in [&saved, again] {
        assert_eq!(result.cost, 0.);
        assert_eq!(result.support, [0, 3]);
        assert_eq!(result.mass, a);
    }
}

#[test]
fn a_representable_gap_can_have_an_unrepresentable_square() {
    use topolab_ot::cost::{pairwise, Metric};

    let gap = 2.0_f64.powi(-540);
    assert_eq!(pairwise(&[0.], &[gap], 1, Metric::Euclidean), Ok(vec![gap]));
    assert!(matches!(
        pairwise(&[0.], &[gap], 1, Metric::SqEuclidean),
        Err(OtError::Unrepresentable(msg)) if msg.contains("underflows")
    ));
    assert_eq!(wasserstein_1d(&[0.], &[gap], &[1.], &[1.], 1.), Ok(gap));
    for result in [
        wasserstein_1d(&[0.], &[gap], &[1.], &[1.], 2.),
        sliced_wasserstein(&[0.], &[gap], 1, &[1.], &[1.], &[1.], 2.),
    ] {
        assert!(matches!(
            result, Err(OtError::Unrepresentable(msg)) if msg.contains("underflows")
        ));
    }
    // Four squares below the rounding threshold sum to the smallest subnormal.
    let side = 2.0_f64.powi(-538);
    assert_eq!(
        pairwise(&[0.; 4], &[side; 4], 4, Metric::SqEuclidean),
        Ok(vec![f64::from_bits(1)])
    );
}

#[test]
fn compensated_totals_can_overflow_after_the_input_scan() {
    // Each small addend rounds away beside MAX, but together they exceed
    // half its last-place spacing. Neither measure can be normalised.
    let small = 2.0_f64.powi(969);
    let w = [f64::MAX, small, small, small];
    assert_eq!(w.iter().sum::<f64>(), f64::MAX);
    let x = [0., 1., 2., 3.];
    assert_eq!(
        wasserstein_1d(&x, &[0.], &w, &[1.], 1.),
        Err(OtError::InvalidWeights("a"))
    );
    assert_eq!(
        wasserstein_1d(&[0.], &x, &[1.], &w, 1.),
        Err(OtError::InvalidWeights("b"))
    );
}

#[test]
fn gw_skips_empty_rows_and_rejects_overflow_in_the_final_sum() {
    use topolab_ot::gromov::{entropic_gromov_wasserstein, EntropicGromovWassersteinOptions};

    // With a singleton target the coupling is fixed. Only the two
    // off-diagonal terms of the occupied source points contribute.
    let opts = EntropicGromovWassersteinOptions {
        max_iter: 0,
        ..Default::default()
    };
    let d = [0., 1., 4., 1., 0., 3., 4., 3., 0.];
    let r = entropic_gromov_wasserstein(&d, &[0., 0.5, 0.5], &[0.], &[1.], &opts).unwrap();
    assert_eq!(r.plan, [0., 0.5, 0.5]);
    assert_eq!(r.gw_discrepancy, 4.5);

    // D²p is finite at both points but 2 * (1e154)^2 exceeds f64::MAX.
    let large = [0., 1e154, 1e154, 0.];
    assert!(matches!(
        entropic_gromov_wasserstein(&large, &[1., 1.], &[0.], &[2.], &opts),
        Err(OtError::Unrepresentable(msg)) if msg.contains("cost overflows")
    ));
}

#[test]
fn detailed_divergence_preserves_the_source_of_a_failed_self_solve() {
    use std::error::Error;
    use topolab_ot::sinkhorn::{sinkhorn_divergence_detailed, DivergenceTerm, SinkhornOptions};

    let err = sinkhorn_divergence_detailed(
        &[1.],
        &[1.],
        &[0.],
        &[0.],
        &[f64::NAN],
        &SinkhornOptions::default(),
    )
    .unwrap_err();
    assert_eq!(err.term, DivergenceTerm::Yy);
    assert_eq!(
        err.source().unwrap().downcast_ref::<OtError>(),
        Some(&OtError::InvalidCost)
    );
}

#[test]
fn default_exponential_matches_the_scalar_path_across_the_normal_range() {
    let eval = musl_math::Exp::default();
    for x in [-745., -709., -1., -0., 0., 1., 709., 710.] {
        assert_eq!(eval.eval(x).to_bits(), musl_math::exp(x).to_bits());
    }
}

#[test]
fn divergence_refuses_invalid_costs_in_each_of_the_three_solves() {
    use topolab_ot::sinkhorn::{sinkhorn_divergence, SinkhornOptions};
    for bad in 0..3 {
        let mut costs = [[0.]; 3];
        costs[bad][0] = f64::INFINITY;
        assert_eq!(
            sinkhorn_divergence(
                &[1.],
                &[1.],
                &costs[0],
                &costs[1],
                &costs[2],
                &SinkhornOptions::default(),
            ),
            Err(OtError::InvalidCost)
        );
    }
}

#[test]
fn diagram_errors_identify_the_invalid_operand() {
    use topolab_ot::persistence::{bottleneck, wasserstein};
    let reversed = [2., 1.];
    assert_eq!(
        wasserstein(&[], &reversed, 2., 2.).unwrap_err(),
        OtError::InvalidDiagram("dgm2")
    );
    assert_eq!(
        bottleneck(&reversed, &[]).unwrap_err(),
        OtError::InvalidDiagram("dgm1")
    );
}

#[test]
fn barycenter_checks_later_histograms_and_the_last_permitted_iterate() {
    let opts = BarycenterOptions {
        reg: 1.,
        max_iter: 2,
        debiased: false,
        ..Default::default()
    };
    assert_eq!(
        barycenter(&[1., -1.], 1, &[0.], &[0.5, 0.5], &opts).unwrap_err(),
        OtError::InvalidWeights("hists")
    );
    let result = barycenter(&[1.], 1, &[0.], &[1.], &opts).unwrap();
    assert_eq!(result.iterations, opts.max_iter);
    assert!(result.converged);
    assert_eq!(result.barycenter, [1.]);
    assert_eq!(result.residual, 0.);
}

#[test]
fn gw_detects_an_overflowing_mixed_precision_gradient() {
    use topolab_ot::gromov::{entropic_gromov_wasserstein, EntropicGromovWassersteinOptions};

    // The constant term fits f64, but the product of the two structure
    // matrices through the initial coupling overflows f32.
    let d = [0., 1e30, 1e30, 0.];
    let p = [0.5, 0.5];
    let opts = EntropicGromovWassersteinOptions {
        mixed_precision: true,
        ..Default::default()
    };
    assert!(matches!(
        entropic_gromov_wasserstein(&d, &p, &d, &p, &opts),
        Err(OtError::Unrepresentable(msg)) if msg.contains("gradient")
    ));
}

#[test]
fn uniform_mass_overflow_is_reported_on_either_side() {
    // Six equal terms sum to MAX in ordinary arithmetic. The low bits
    // recovered by compensated summation put the total over the limit.
    let w = [f64::from_bits(0x7fc5_5555_5555_5555); 6];
    assert_eq!(w.iter().sum::<f64>(), f64::MAX);
    let x = [5., 0., 1., 3., 2., 4.];
    assert_eq!(
        wasserstein_1d(&x, &[0.], &w, &[1.], 1.),
        Err(OtError::InvalidWeights("a"))
    );
    assert_eq!(
        wasserstein_1d(&[0.], &x, &[1.], &w, 1.),
        Err(OtError::InvalidWeights("b"))
    );
}

#[test]
fn weighted_slices_propagate_cost_overflow_after_a_finite_projection() {
    let x = [0., 0., 1., 1e200];
    let a = [0.25, 0.75];
    let solve = |dirs: &[f64]| sliced_wasserstein(&x, &[0., 0.], 2, &a, &[1.], dirs, 2.);
    assert_eq!(solve(&[1., 0.]), Ok(0.75_f64.sqrt()));
    assert_eq!(
        solve(&[1., 0., 0., 1.]),
        Err(OtError::Unrepresentable(
            "a cost |x − y|^p overflows: rescale the points or lower p"
        ))
    );
}

#[test]
fn a_plain_barycenter_rejects_a_vanishing_first_iterate() {
    // At opposite ends of the support, the first geometric means
    // contain exp(-cost / 2) in both entries.
    let opts = BarycenterOptions {
        reg: 1.0,
        overrelaxation: false,
        max_iter: 1,
        ..Default::default()
    };
    let solve = |c| barycenter(&[1., 0., 0., 1.], 2, &[0., c, c, 0.], &[1., 1.], &opts);
    assert_eq!(solve(0.).unwrap().barycenter, [0.5, 0.5]);
    assert_eq!(
        solve(2000.).unwrap_err(),
        OtError::InvalidWeights("barycenter")
    );
}

#[test]
fn final_pricing_pass_respects_the_pivot_limit() {
    // The two costs in column 0 differ by 3, below one ulp of column 1.
    // After the first pivot the improvement needs the full precision pass.
    let a = [1., 2.];
    let c = [4., 1e17, 1., 1e17];
    let solve = |max_pivots| emd(&a, &a, &c, &EmdOptions { max_pivots });
    assert_eq!(solve(1).unwrap_err(), OtError::IterationLimit);
    let r = solve(2).unwrap();
    assert_eq!(r.pivots, 2);
    assert_eq!(r.plan, [0., 1., 1., 1.]);
}

#[test]
fn diagonal_nodes_count_towards_the_dense_diagram_budget() {
    let d = [0., 1.].repeat(4096);
    let err = topolab_ot::persistence::wasserstein(&d, &d, 1., 2.).unwrap_err();
    assert!(matches!(
        err,
        OtError::TooLarge {
            needed: 16_785_409,
            limit: 16_777_216,
            ..
        }
    ));
}

#[test]
fn exact_transport_at_the_limits_of_the_cost_range() {
    for s in [8e307, 1e308, 1.7e308, f64::MAX, 1e-308, 1e-310] {
        let c = [s, s, s / 2.0, s];
        for w in [0.25, 0.5] {
            let a = [w, 1.0 - w];
            let b = [a[1], a[0]];
            let r = emd(&a, &b, &c, &EmdOptions { max_pivots: 1 }).unwrap();
            assert_eq!(r.plan, [0.0, w, 1.0 - w, 0.0], "s={s:e}, w={w}");
            assert_eq!(r.pivots, usize::from(w == 0.25));
            assert!((r.cost / s - (1.0 + w) / 2.0).abs() < 1e-12);
            verify(&a, &b, &c, &r, 1e-9).unwrap();
        }
    }
}

#[test]
fn exact_transport_preserves_small_costs_next_to_large_ones() {
    for w in [0.25, 0.5] {
        let a = [w, 1.0 - w];
        let b = [a[1], a[0]];
        for small in [1e-100, 1e-308] {
            let c = [1e308, small, small, 1e308];
            let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
            assert_eq!(r.plan, [0.0, w, 1.0 - w, 0.0]);
            assert!((r.cost / small - 1.0).abs() < 1e-14);
            verify(&a, &b, &c, &r, 1e-9).unwrap();
        }
    }
}

#[test]
fn exact_transport_commutes_with_binary_scaling() {
    for w in [0.25, 0.5] {
        let a = [w, 1.0 - w];
        let b = [a[1], a[0]];
        for c in [[1.0, 1.0, 0.5, 1.0], [-0.5, -1.0, 0.25, 0.0], [1.0; 4]] {
            let base = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
            // Every power for which the dyadic inputs and products stay exact.
            for k in -1070..=1023 {
                let f = if k < -1022 {
                    f64::from_bits(1 << (1074 + k))
                } else {
                    2.0_f64.powi(k)
                };
                let scaled = c.map(|x| x * f);
                let r = emd(&a, &b, &scaled, &EmdOptions::default()).unwrap();
                assert_eq!(r.plan, base.plan, "k={k}");
                assert_eq!(r.cost, base.cost * f, "k={k}");
                verify(&a, &b, &scaled, &r, 1e-9).unwrap();
            }
        }
    }
}

#[test]
fn exact_transport_refuses_unrepresentable_results() {
    for w in [[2.0, 2.0], [1.0, 3.0]] {
        let err = emd(&w, &w, &[1e308; 4], &EmdOptions::default()).unwrap_err();
        assert_eq!(
            err,
            OtError::Unrepresentable(
                "exact transport exceeds floating-point range. Rescale the costs or weights."
            )
        );
    }
}
