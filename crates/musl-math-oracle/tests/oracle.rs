//! musl-math against the recorded results of musl (src/lib.rs
//! describes the corpus and the fixtures). Bit for bit; a NaN as "is NaN".

use musl_math_oracle::{check_committed, edges, ranges, Func, Imp, RANGE_CASES};

fn assert_matches_musl(func: Func) {
    let report = check_committed(func, Imp::MuslMath).unwrap_or_else(|e| panic!("{e}"));
    assert!(report.ok(), "{report}");
    assert_eq!(report.cases, ranges(func).len() * RANGE_CASES);
}

#[test]
fn exp_is_musls_bit_for_bit() {
    assert_matches_musl(Func::Exp);
}

/// `musl_math::Exp` (the table's address taken once, for loops) is the same
/// `exp`.
#[test]
fn the_loop_form_of_exp_is_musls_bit_for_bit() {
    let report = check_committed(Func::Exp, Imp::MuslMathExpLoop).unwrap_or_else(|e| panic!("{e}"));
    assert!(report.ok(), "{report}");
    assert_eq!(report.cases, ranges(Func::Exp).len() * RANGE_CASES);
}

#[test]
fn log_is_musls_bit_for_bit() {
    assert_matches_musl(Func::Log);
}

#[test]
fn pow_is_musls_bit_for_bit() {
    assert_matches_musl(Func::Pow);
}

#[test]
fn hypot_is_musls_bit_for_bit() {
    assert_matches_musl(Func::Hypot);
}

#[test]
fn the_corpus_has_a_million_random_cases_per_function_and_the_edges() {
    for func in Func::ALL {
        assert!(
            ranges(func).len() * RANGE_CASES >= 1_000_000,
            "{}",
            func.name()
        );
        assert!(edges(func).len() / func.arity() >= 2_000, "{}", func.name());
    }
}

/// The corpus reaches every special value: both zeros, both infinities and a
/// NaN in every argument position.
#[test]
fn the_edges_hold_the_special_values_in_every_position() {
    for func in Func::ALL {
        let a = func.arity();
        let e = edges(func);
        for pos in 0..a {
            let col: Vec<f64> = e.chunks_exact(a).map(|c| c[pos]).collect();
            for want in [0.0f64, -0.0, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(
                    col.iter().any(|v| v.to_bits() == want.to_bits()),
                    "{} arg {pos}: {want:?}",
                    func.name()
                );
            }
            assert!(
                col.iter().any(|v| v.is_nan()),
                "{} arg {pos}: NaN",
                func.name()
            );
        }
    }
}

/// Prints how the platform's libm (Rust's `f64` methods) compares, for the
/// record; `cargo test -- --ignored --nocapture`.
#[test]
#[ignore]
fn report_the_platform_libm() {
    for func in Func::ALL {
        println!("{}", check_committed(func, Imp::Std).unwrap());
    }
}
