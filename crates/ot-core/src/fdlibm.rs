//! `log` from fdlibm, as written: the natural logarithm that V8 (and so
//! Node and Chrome) compiles for `Math.log`, here so that
//! [`crate::directions`] gives the same bits on every host and target.
//!
//! A Rust translation of `__ieee754_log` (`e_log.c`) of fdlibm 5.3, with
//! this notice, which its licence requires to be kept:
//!
//! > Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//! >
//! > Developed at SunSoft, a Sun Microsystems, Inc. business.
//! > Permission to use, copy, modify, and distribute this
//! > software is freely granted, provided that this notice
//! > is preserved.
//!
//! Rust neither fuses nor reorders floating-point operations, so every
//! operation here rounds as the C source's does. V8's copy (its
//! `src/base/ieee754.cc`) is the same code, and x86-64 Node 24.4 agrees with
//! this function on all 25.7 million arguments tried (2026-10-15). On arm64
//! hosts clang contracts V8's copy into fused multiply-adds, and
//! `Math.log` there differs from this by one ulp in about 1.2 % of
//! arguments; `std`'s `f64::ln` is the platform's `log`, a third
//! implementation.

// The constants are spelled as in e_log.c (more digits than a double holds;
// each reads as the bit pattern in its comment).
#![allow(clippy::excessive_precision)]

const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01; // 3fe62e42 fee00000
const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10; // 3dea39ef 35793c76
const TWO54: f64 = 1.801_439_850_948_198_400_00e+16; // 43500000 00000000
const LG1: f64 = 6.666_666_666_666_735_130e-01; // 3FE55555 55555593
const LG2: f64 = 3.999_999_999_940_941_908e-01; // 3FD99999 9997FA04
const LG3: f64 = 2.857_142_874_366_239_149e-01; // 3FD24924 94229359
const LG4: f64 = 2.222_219_843_214_978_396e-01; // 3FCC71C5 1D8E78AF
const LG5: f64 = 1.818_357_216_161_805_012e-01; // 3FC74664 96CB03DE
const LG6: f64 = 1.531_383_769_920_937_332e-01; // 3FC39A09 D078C69F
const LG7: f64 = 1.479_819_860_511_658_591e-01; // 3FC2F112 DF3E5244

/// The high 32 bits of `x`, signed (fdlibm's `__HI`).
#[inline]
fn high(x: f64) -> i32 {
    (x.to_bits() >> 32) as u32 as i32
}

/// `x` with its high 32 bits replaced (fdlibm's `__HI(x) = h`).
#[inline]
fn with_high(x: f64, h: i32) -> f64 {
    f64::from_bits((x.to_bits() & 0xffff_ffff) | (u64::from(h as u32) << 32))
}

/// `ln(x)`: `−∞` at `±0`, `NaN` below zero and for `NaN`, `+∞` at `+∞`.
/// Error below 1 ulp (fdlibm's claim).
///
/// Method (fdlibm's comment): write `x = 2ᵏ (1 + f)` with
/// `√2/2 < 1 + f < √2`, so `ln x = k ln 2 + ln(1 + f)`; with
/// `s = f / (2 + f)`, `ln(1 + f) = 2s + 2s³/3 + 2s⁵/5 + …`, evaluated as
/// `f − s (f − R)` or `f − (f²/2 − s (f²/2 + R))` with a degree-14 minimax
/// polynomial `R(s²)`, and `k ln 2` split in two parts.
pub(crate) fn log(x: f64) -> f64 {
    let mut x = x;
    let mut hx = high(x);
    let lx = x.to_bits() as u32;
    let mut k: i32 = 0;
    if hx < 0x0010_0000 {
        // x < 2⁻¹⁰²²
        if ((hx & 0x7fff_ffff) as u32 | lx) == 0 {
            return f64::NEG_INFINITY; // log(±0) = −∞
        }
        if hx < 0 {
            return f64::NAN; // log(−#) = NaN
        }
        // subnormal: scale up
        k -= 54;
        x *= TWO54;
        hx = high(x);
    }
    if hx >= 0x7ff0_0000 {
        return x + x;
    }
    k += (hx >> 20) - 1023;
    hx &= 0x000f_ffff;
    let i = (hx + 0x95f64) & 0x0010_0000;
    // normalise x or x/2
    x = with_high(x, hx | (i ^ 0x3ff0_0000));
    k += i >> 20;
    let f = x - 1.0;
    let dk = f64::from(k);
    if (0x000f_ffff & (2 + hx)) < 3 {
        // −2⁻²⁰ ≤ f < 2⁻²⁰
        if f == 0.0 {
            return if k == 0 {
                0.0
            } else {
                dk * LN2_HI + dk * LN2_LO
            };
        }
        let r = f * f * (0.5 - 0.333_333_333_333_333_33 * f);
        return if k == 0 {
            f - r
        } else {
            dk * LN2_HI - ((r - dk * LN2_LO) - f)
        };
    }
    let s = f / (2.0 + f);
    let z = s * s;
    let mut i = hx - 0x6147a;
    let w = z * z;
    let j = 0x6b851 - hx;
    let t1 = w * (LG2 + w * (LG4 + w * LG6));
    let t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    i |= j;
    let r = t2 + t1;
    if i > 0 {
        let hfsq = 0.5 * f * f;
        if k == 0 {
            f - (hfsq - s * (hfsq + r))
        } else {
            dk * LN2_HI - ((hfsq - (s * (hfsq + r) + dk * LN2_LO)) - f)
        }
    } else if k == 0 {
        f - s * (f - r)
    } else {
        dk * LN2_HI - ((s * (f - r) - dk * LN2_LO) - f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One argument per branch, with V8's `Math.log` on x86-64 (Node 24.4.0)
    /// as the expected bits.
    #[test]
    fn every_branch_matches_v8() {
        let cases: &[(f64, u64)] = &[
            (0.0, 0xfff0_0000_0000_0000),
            (-0.0, 0xfff0_0000_0000_0000),
            (1.0, 0),
            (f64::INFINITY, 0x7ff0_0000_0000_0000),
            // log(2) = ln2_hi + ln2_lo (f = 0, k = 1)
            (2.0, 0x3fe6_2e42_fefa_39ef),
            (0.5, 0xbfe6_2e42_fefa_39ef),
        ];
        for &(x, bits) in cases {
            assert_eq!(log(x).to_bits(), bits, "log({x:e})");
        }
        assert!(log(-1.0).is_nan());
        assert!(log(f64::NEG_INFINITY).is_nan());
        assert!(log(f64::NAN).is_nan());
    }

    /// `Math.log` of x86-64 Node 24.4.0 on 2,866 arguments: subnormals,
    /// powers of two and their neighbours, arguments near 1, the generator's
    /// `q`, and random bit patterns (`test/fixtures/js_math.json`).
    #[test]
    fn matches_x86_64_v8_on_the_recorded_arguments() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../test/fixtures/js_math.json")).unwrap();
        let bits = |v: &serde_json::Value| u64::from_str_radix(v.as_str().unwrap(), 16).unwrap();
        let cases = fx["log"].as_array().unwrap();
        assert!(cases.len() > 2800);
        for pair in cases {
            let (x, want) = (f64::from_bits(bits(&pair[0])), bits(&pair[1]));
            let got = log(x).to_bits();
            // NaN payloads are not part of the contract
            let same =
                got == want || (f64::from_bits(got).is_nan() && f64::from_bits(want).is_nan());
            assert!(same, "log({x:e}): {got:016x} vs V8 {want:016x}");
        }
    }
}
