//! Independent marginal sums of the public returned plan, without solver helpers.
use topolab_ot::sinkhorn::{sinkhorn, Method, SinkhornOptions};

#[test]
fn convergence_certifies_the_plan_returned_to_the_caller() {
    type Problem<'a> = (&'a [f64], &'a [f64], &'a [f64], f64);
    let cases: &[Problem<'_>] = &[
        (&[0.3, 0.7], &[0.6, 0.4], &[0.0, 0.2, 0.8, 0.1], 0.05),
        (&[0.5, 0.5], &[0.25, 0.75], &[0.0; 4], 1.0),
        (
            &[0.1, 0.2, 0.7],
            &[0.1, 0.2, 0.7],
            &[0.0, 0.4, 0.8, 0.4, 0.0, 0.3, 0.8, 0.3, 0.0],
            0.2,
        ),
        (&[0.5, 0.5], &[0.3, 0.7], &[5000.0, 5000.0, 0.0, 1.0], 1.0),
    ];
    for (case, &(a, b, cost, reg)) in cases.iter().enumerate() {
        for method in [Method::SinkhornStabilized, Method::SinkhornKnopp] {
            for overrelaxation in [false, true] {
                for epsilon_scaling in [None, Some(0.5)] {
                    for tol in [0.0, f64::EPSILON / 4.0, f64::EPSILON, 1e-15, 1e-9] {
                        for max_iter in [0, 1, 1000] {
                            let opts = SinkhornOptions {
                                reg,
                                method,
                                overrelaxation,
                                epsilon_scaling,
                                tol,
                                max_iter,
                                ..Default::default()
                            };
                            let result = sinkhorn(a, b, cost, &opts).unwrap();
                            let plan = result.plan(a, b, cost, reg).unwrap();
                            let mut residual = 0.0;
                            for (i, &ai) in a.iter().enumerate() {
                                residual +=
                                    (plan[i * b.len()..(i + 1) * b.len()].iter().sum::<f64>() - ai)
                                        .abs();
                            }
                            for (j, &bj) in b.iter().enumerate() {
                                residual +=
                                    ((0..a.len()).map(|i| plan[i * b.len() + j]).sum::<f64>() - bj)
                                        .abs();
                            }
                            assert_eq!(result.converged, residual.is_finite() && residual <= tol,
                                "case={case}, options={opts:?}, reported={}, returned={residual:e}, result={result:?}", result.marginal_error);
                            assert_eq!(
                                result.marginal_error, residual,
                                "reported residual must use returned plan arithmetic"
                            );
                            if !result.converged && epsilon_scaling.is_none() {
                                assert_eq!(
                                    result.iterations, max_iter,
                                    "failed certification must continue"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
