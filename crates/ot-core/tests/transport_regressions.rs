use ot_core::certificate::verify;
use ot_core::emd::{emd, EmdOptions, EmdResult};
use ot_core::one_d::{sliced_wasserstein, wasserstein_1d};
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
