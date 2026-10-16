//! musl-math against the recorded results of Emscripten's musl on
//! `wasm32-unknown-unknown`, built with this workspace's target features
//! (`.cargo/config.toml`: `+simd128` and the others the shipped module uses),
//! executed in Node via `wasm-bindgen-test-runner`:
//! `cargo test -p ot-wasm --release --target wasm32-unknown-unknown --test musl_math`.
//! `crates/musl-math-oracle/tests/oracle.rs` runs the same check natively.
#![cfg(target_arch = "wasm32")]

use musl_math_oracle::{check_committed, ranges, Func, Imp, RANGE_CASES};
use wasm_bindgen_test::*;

fn assert_matches_musl(func: Func) {
    let report = check_committed(func, Imp::MuslMath).unwrap_or_else(|e| panic!("{e}"));
    assert!(report.ok(), "{report}");
    assert_eq!(report.cases, ranges(func).len() * RANGE_CASES);
}

#[wasm_bindgen_test]
fn exp_is_musls_bit_for_bit() {
    assert_matches_musl(Func::Exp);
}

#[wasm_bindgen_test]
fn log_is_musls_bit_for_bit() {
    assert_matches_musl(Func::Log);
}

#[wasm_bindgen_test]
fn pow_is_musls_bit_for_bit() {
    assert_matches_musl(Func::Pow);
}

#[wasm_bindgen_test]
fn hypot_is_musls_bit_for_bit() {
    assert_matches_musl(Func::Hypot);
}

/// Rust's own `pow` on this target (compiler_builtins' libm) is not musl's:
/// the oracle tells the two apart, so its passing above is not vacuous.
#[wasm_bindgen_test]
fn the_oracle_tells_compiler_builtins_pow_from_musls() {
    let report = check_committed(Func::Pow, Imp::Std).unwrap_or_else(|e| panic!("{e}"));
    assert!(!report.ok(), "{report}");
}
