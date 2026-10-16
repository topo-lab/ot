//! musl's `exp`, `log`, `pow` and `hypot`, ported to Rust operation for
//! operation, so that the Rust engines give the same bits on every target as
//! the shipped Emscripten module, which links Emscripten's musl.
//!
//! Why: Rust's `f64::exp`, `ln`, `powf` and `hypot` are the platform's libm
//! natively and compiler_builtins' libm on `wasm32-unknown-unknown` (the
//! wasm-bindgen module), and those differ from musl's by 1 ulp on about 10%
//! (exp, pow), 2% (log) and 13% (hypot) of arguments. For exp, pow and log,
//! musl's results are the correctly rounded ones in all but about 0.25% of
//! the differing cases (`research/rust-port-2026-10/15-wasm-bindgen-shadow.md`).
//! For hypot it is the other way round: compiler_builtins' result was the
//! correctly rounded one in 2,000 of 2,000 differing cases in `[-10, 10]²`
//! (200-bit mpmath); [`hypot`] keeps musl's for bit parity with the C++ it
//! replaces, not for accuracy.
//!
//! The sources (musl 1.2 as Emscripten 4.0.15 ships it, `src/math`):
//! `exp.c`, `pow.c` and `log.c` are Szabolcs Nagy's routines from Arm
//! Limited's optimized-routines (MIT), with the tables of `exp_data.c`,
//! `pow_data.c` and `log_data.c` (`src/data.rs`, generated from them);
//! `hypot.c` is musl's own (MIT). The port takes the paths a WebAssembly
//! build compiles: no `__FP_FAST_FMA` (WebAssembly has no fused
//! multiply-add, so `log`'s and `pow`'s FMA paths are not compiled),
//! `TOINT_INTRINSICS` 0, `EXP_USE_TOINT_NARROW` 0, `WANT_ROUNDING` 1,
//! `FLT_EVAL_METHOD` 0 (`double_t` is `double`), and `issignaling_inline`
//! 0 (a signalling NaN is not told apart). Floating-point exceptions
//! (`fp_barrier`, `fp_force_eval`, `__math_oflow` and friends) are not
//! modelled: only the values are. Rust neither contracts `a * b + c` into a
//! fused multiply-add nor reassociates, so each expression keeps C's
//! evaluation order; every integer operation that may wrap in C's unsigned
//! arithmetic wraps here too.
//!
//! `rust/musl-math-oracle` checks the four functions against musl's
//! recorded results, bit for bit, natively and on `wasm32-unknown-unknown`.
//!
//! Copyright notices: `exp.c`, `pow.c`, `log.c` and their data, "Copyright
//! (c) 2018, Arm Limited. SPDX-License-Identifier: MIT"; musl, "Copyright ©
//! 2005-2020 Rich Felker, et al.", MIT. The licence texts are in
//! `THIRD_PARTY_LICENSES.md`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
// The expressions are musl's, kept in its shape: `lo = 1.0 - hi + y + lo`
// (not `lo += ...`) and `(x - x) / (x - x)` for a NaN.
#![allow(clippy::assign_op_pattern, clippy::eq_op)]

mod data;
mod exp;
mod hypot;
mod log;
mod pow;

pub use exp::exp;
pub use hypot::hypot;
pub use log::log;
pub use pow::pow;

/// `asuint64`.
#[inline(always)]
fn asuint64(x: f64) -> u64 {
    x.to_bits()
}

/// `asdouble`.
#[inline(always)]
fn asdouble(i: u64) -> f64 {
    f64::from_bits(i)
}

/// Top 12 bits of a double (sign and exponent bits).
#[inline(always)]
fn top12(x: f64) -> u32 {
    (asuint64(x) >> 52) as u32
}

/// `__math_xflow(sign, y)`: `(sign ? -y : y) * y`.
#[inline(always)]
fn xflow(sign: u32, y: f64) -> f64 {
    (if sign != 0 { -y } else { y }) * y
}

/// `__math_oflow(sign)`: ±∞ (`0x1p769` squared).
#[inline(always)]
fn oflow(sign: u32) -> f64 {
    xflow(sign, f64::from_bits(0x7000_0000_0000_0000))
}

/// `__math_uflow(sign)`: ±0 (`0x1p-767` squared).
#[inline(always)]
fn uflow(sign: u32) -> f64 {
    xflow(sign, f64::from_bits(0x1000_0000_0000_0000))
}

/// `__math_invalid(x)`: `(x - x) / (x - x)`, a NaN.
#[inline(always)]
fn invalid(x: f64) -> f64 {
    (x - x) / (x - x)
}

/// `__math_divzero(sign)`: `(sign ? -1.0 : 1.0) / 0.0`.
#[inline(always)]
fn divzero(sign: u32) -> f64 {
    (if sign != 0 { -1.0 } else { 1.0 }) / 0.0
}
