use super::super::{EmdOptions, EmdSolver, NetworkSimplex, ASSIGNMENT_MAX};
use super::tests::rng;
use super::*;
use crate::OtError;
use serde::Deserialize;

fn assert_bits(actual: &[f64], expected: &[f64], field: &str) {
    assert_eq!(actual.len(), expected.len(), "{field} length");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{field}[{i}]");
    }
}

fn assert_plan(actual: &EmdSparse, expected: &EmdSparse) {
    assert_eq!(actual.support, expected.support);
    assert_eq!(actual.pivots, expected.pivots);
    assert_eq!(actual.cost.to_bits(), expected.cost.to_bits());
    assert_bits(&actual.mass, &expected.mass, "mass");
    assert_bits(&actual.u, &expected.u, "row dual");
    assert_bits(&actual.v, &expected.v, "column dual");
}

fn compare(n: usize, c: &[f64], w: f64) -> (Outcome, EmdSparse) {
    let (mut actual, mut scalar) = (EmdSparse::default(), EmdSparse::default());
    let outcome = Work::new().solve(n, c, w, &mut actual);
    assert_eq!(
        outcome,
        Work::new().solve_with::<true>(n, c, w, 0, &mut scalar),
        "n={n}"
    );
    if outcome == Outcome::Solved {
        assert_plan(&actual, &scalar);
    }
    (outcome, scalar)
}

#[test]
fn assignment_scipy_kernel_parity() {
    #[derive(Deserialize)]
    struct Cases {
        cases: Vec<Case>,
    }
    #[derive(Deserialize)]
    struct Case {
        n: usize,
        cost: Vec<f64>,
        opt: f64,
    }
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test/fixtures/assignment_scipy.json"
    );
    let fixture: Cases = serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
    for Case { n, cost, opt } in fixture.cases {
        let (outcome, result) = compare(n, &cost, 1.0 / n as f64);
        assert_eq!(outcome, Outcome::Solved, "n={n}");
        assert!((result.cost * n as f64 - opt).abs() < 1e-9, "n={n}");
    }

    #[derive(Deserialize)]
    struct Upstream {
        input: Input,
        expected: Expected,
    }
    #[derive(Deserialize)]
    struct Input {
        a: Vec<f64>,
        #[serde(rename = "M")]
        cost: Vec<f64>,
    }
    #[derive(Deserialize)]
    struct Expected {
        cost: f64,
    }
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../packages/ot-wasm/test/fixtures/upstream/scipy"
    );
    for i in 0..8 {
        for j in 0..2 {
            let path = format!("{dir}/assignment-{i}-{j}.json");
            let case: Upstream =
                serde_json::from_reader(std::fs::File::open(&path).unwrap()).unwrap();
            let (outcome, result) = compare(case.input.a.len(), &case.input.cost, 1.0);
            assert_eq!(outcome, Outcome::Solved, "{path}");
            assert_eq!(result.cost, case.expected.cost, "{path}");
        }
    }
}

#[test]
fn random_tied_and_nonfinite_assignment_kernel_parity() {
    let mut next = rng(0x47cd_813a_8464_9f17);
    let mut solver = EmdSolver::new();
    for n in 1..=48 {
        let a = vec![1.0; n];
        for _ in 0..4 {
            let mut c: Vec<_> = (0..n * n).map(|_| (next() * 8.0).floor() - 3.0).collect();
            let (outcome, scalar) = compare(n, &c, 1.0);
            assert_eq!(outcome, Outcome::Solved, "n={n}");
            let j = (next() * c.len() as f64) as usize;
            let finite = c[j];
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                c[j] = invalid;
                assert_eq!(compare(n, &c, 1.0).0, Outcome::NonFinite, "n={n}");
                assert!(matches!(
                    solver.solve(&a, &a, &c, &EmdOptions::default()),
                    Err(OtError::InvalidCost)
                ));
            }
            c[j] = finite;
            assert_plan(
                solver.solve(&a, &a, &c, &EmdOptions::default()).unwrap(),
                &scalar,
            );
        }
    }
}

#[test]
fn assignment_kernel_parity_through_cutoff() {
    assert_eq!(ASSIGNMENT_MAX, 512);
    let opts = EmdOptions::default();
    let mut solver = EmdSolver::new();
    for n in 1..=600 {
        let a = vec![1.0; n];
        let mut c = vec![10.0; n * n];
        for i in 0..n {
            c[i * (n + 1)] = 0.0;
        }
        if n > 1 {
            // Column reduction leaves a free row, and the simplex's greedy
            // initial plan needs a pivot to reach the optimal swap.
            c[1] = 1.0;
            c[n] = 0.0;
            c[n + 1] = 2.0;
        }
        let (outcome, scalar) = compare(n, &c, 1.0);
        assert_eq!(outcome, Outcome::Solved, "n={n}");
        let actual = solver.solve(&a, &a, &c, &opts).unwrap();
        if n <= ASSIGNMENT_MAX {
            assert_plan(actual, &scalar);
        } else {
            let mut simplex = NetworkSimplex::new(n, n, &c, &opts);
            simplex.init(&a, &a).unwrap();
            simplex.solve().unwrap();
            assert_plan(actual, &simplex.extract(0).unwrap());
            assert!(actual.pivots > 0, "n={n}");
            assert_eq!(actual.support, scalar.support, "n={n}");
        }
    }
}

#[test]
fn assignment_kernel_ties_and_nonfinite_lanes() {
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    for (row, distance, expected) in [
        (
            vec![nan, 4.0, 2.0, 3.0, 2.0, inf, 4.0, 5.0, 3.0],
            vec![inf; 9],
            (2.0, 2, true),
        ),
        (
            vec![inf, 4.0, nan, 5.0, 3.0, 4.0, 3.0],
            vec![inf; 7],
            (3.0, 4, false),
        ),
        (
            vec![0.0, -0.0, nan, inf],
            vec![-0.0, inf, inf, inf],
            (-0.0, 0, true),
        ),
        (vec![inf, nan, inf, inf], vec![inf; 4], (inf, NONE, true)),
    ] {
        let mut price = vec![0.0; row.len()];
        let (mut d, mut ds) = (distance.clone(), distance);
        let mut pred = vec![3; row.len()];
        let mut ps = pred.clone();
        let actual = kernels::relax::<false>(&row, &price, 0.0, &mut d, &mut pred, 7);
        let scalar = kernels::relax::<true>(&row, &price, 0.0, &mut ds, &mut ps, 7);
        for (value, first, tie) in [actual, scalar] {
            assert_eq!(
                (value.to_bits(), first, tie),
                (expected.0.to_bits(), expected.1, expected.2)
            );
        }
        assert_bits(&d, &ds, "relaxed distance");
        assert_eq!(pred, ps);

        let mut vs = price.clone();
        let actual = kernels::reduce::<false>(&row, &mut price, &mut pred, 11);
        let scalar = kernels::reduce::<true>(&row, &mut vs, &mut ps, 11);
        assert!(actual.is_nan() && scalar.is_nan());
        assert_bits(&price, &vs, "column price");
        assert_eq!(pred, ps);
    }
}

#[test]
fn assignment_relax_preserves_subtraction_order() {
    let big = (1u64 << 54) as f64;
    let row = [big, f64::INFINITY, 1.0, 0.0];
    let price = [big, f64::INFINITY, 0.0, f64::NEG_INFINITY];
    for relax in [kernels::relax::<false>, kernels::relax::<true>] {
        let mut d = [f64::INFINITY; 4];
        let mut pred = [3; 4];
        assert_eq!(
            relax(&row, &price, 1.0, &mut d, &mut pred, 7),
            (-1.0, 0, false)
        );
        assert_bits(&d, &[-1.0, f64::INFINITY, 0.0, f64::INFINITY], "distance");
        assert_eq!(pred, [7, 3, 7, 3]);
    }
}

#[test]
#[ignore = "set OT_P5_A and OT_P5_B to the site harness's P5 f64le clouds"]
fn p5_assignment_kernel_parity() {
    fn cloud(var: &str) -> Vec<[f64; 2]> {
        let data = std::fs::read(std::env::var_os(var).expect(var)).unwrap();
        assert_eq!(data.len() % 16, 0);
        data.chunks_exact(16)
            .map(|p| {
                [
                    f64::from_le_bytes(p[..8].try_into().unwrap()),
                    f64::from_le_bytes(p[8..].try_into().unwrap()),
                ]
            })
            .collect()
    }
    let a = cloud("OT_P5_A");
    let b = cloud("OT_P5_B");
    for n in [250, 500, 512, 513, 750, 1000] {
        let mut c = Vec::with_capacity(n * n);
        for [x, y] in &a[..n] {
            for [s, t] in &b[..n] {
                let dx = x - s;
                let dy = y - t;
                c.push(dx * dx + dy * dy);
            }
        }
        assert_eq!(compare(n, &c, 1.0 / n as f64).0, Outcome::Solved, "n={n}");
    }
}
