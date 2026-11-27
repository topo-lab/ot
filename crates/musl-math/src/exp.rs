//! `exp.c` of musl (Arm Limited's optimized-routines, MIT; Copyright (c)
//! 2018, Arm Limited), ported line for line. Worst-case error 0.511 ulp
//! without FMA.

use crate::data::{EXP_INVLN2N, EXP_NEGLN2HIN, EXP_NEGLN2LON, EXP_POLY, EXP_SHIFT, EXP_TAB};
use crate::{asdouble, asuint64, oflow, top12, uflow};

pub(crate) const EXP_TABLE_BITS: u32 = 7;
pub(crate) const N: u64 = 1 << EXP_TABLE_BITS;
pub(crate) const C2: f64 = EXP_POLY[0];
pub(crate) const C3: f64 = EXP_POLY[1];
pub(crate) const C4: f64 = EXP_POLY[2];
pub(crate) const C5: f64 = EXP_POLY[3];

/// `top12(0x1p-54)`.
pub(crate) const TOP12_TINY: u32 = 0x3c9;
/// `top12(512.0)`.
pub(crate) const TOP12_512: u32 = 0x408;
/// `top12(1024.0)`.
pub(crate) const TOP12_1024: u32 = 0x409;

/// Handle cases that may overflow or underflow when computing the result
/// that is `scale * (1 + tmp)` without intermediate rounding. The bit
/// representation of `scale` is in `sbits`, however it has a computed
/// exponent that may have overflown into the sign bit so that needs to be
/// adjusted before using it as a double. `(int32_t)ki` is the `k` used in
/// the argument reduction and exponent adjustment of `scale`, positive `k`
/// here means the result may overflow and negative `k` means the result may
/// underflow.
#[inline(never)]
fn specialcase(tmp: f64, mut sbits: u64, ki: u64) -> f64 {
    if ki & 0x8000_0000 == 0 {
        // k > 0, the exponent of scale might have overflowed by <= 460.
        sbits = sbits.wrapping_sub(1009u64 << 52);
        let scale = asdouble(sbits);
        return f64::from_bits(0x7f00_0000_0000_0000) * (scale + scale * tmp); // 0x1p1009
    }
    // k < 0, need special care in the subnormal range.
    sbits = sbits.wrapping_add(1022u64 << 52);
    let scale = asdouble(sbits);
    let mut y = scale + scale * tmp;
    if y < 1.0 {
        // Round y to the right precision before scaling it into the
        // subnormal range to avoid double rounding that can cause 0.5+E/2
        // ulp error where E is the worst-case ulp error outside the
        // subnormal range.
        let mut lo = scale - y + scale * tmp;
        let hi = 1.0 + y;
        lo = 1.0 - hi + y + lo;
        y = (hi + lo) - 1.0;
        // Avoid -0.0 with downward rounding (WANT_ROUNDING).
        if y == 0.0 {
            y = 0.0;
        }
        // (The underflow exception is not modelled.)
    }
    f64::from_bits(0x0010_0000_0000_0000) * y // 0x1p-1022
}

/// `exp(x)`: musl's, bit for bit.
pub fn exp(x: f64) -> f64 {
    exp_with(x, &EXP_TAB)
}

/// musl's `exp`, reading `T` (`__exp_data.tab`) from `tab`.
#[inline(always)]
fn exp_with(x: f64, tab: &[u64; 2 * N as usize]) -> f64 {
    let mut abstop = top12(x) & 0x7ff;
    if abstop.wrapping_sub(TOP12_TINY) >= TOP12_512 - TOP12_TINY {
        if abstop.wrapping_sub(TOP12_TINY) >= 0x8000_0000 {
            // Avoid spurious underflow for tiny x. Note: 0 is common input.
            return 1.0 + x; // WANT_ROUNDING
        }
        if abstop >= TOP12_1024 {
            if asuint64(x) == asuint64(f64::NEG_INFINITY) {
                return 0.0;
            }
            if abstop >= top12(f64::INFINITY) {
                return 1.0 + x;
            }
            return if asuint64(x) >> 63 != 0 {
                uflow(0)
            } else {
                oflow(0)
            };
        }
        // Large x is special cased below.
        abstop = 0;
    }

    // exp(x) = 2^(k/N) * exp(r), with exp(r) in [2^(-1/2N),2^(1/2N)].
    // x = ln2/N*k + r, with int k and r in [-ln2/2N, ln2/2N].
    let z = EXP_INVLN2N * x;
    // z - kd is in [-1, 1] in non-nearest rounding modes (neither
    // TOINT_INTRINSICS nor EXP_USE_TOINT_NARROW).
    let mut kd = z + EXP_SHIFT;
    let ki = asuint64(kd);
    kd -= EXP_SHIFT;
    let r = x + kd * EXP_NEGLN2HIN + kd * EXP_NEGLN2LON;
    // 2^(k/N) ~= scale * (1 + tail).
    let idx = (2 * (ki % N)) as usize;
    let top = ki << (52 - EXP_TABLE_BITS);
    let tail = asdouble(tab[idx]);
    // This is only a valid scale when -1023*N < k < 1024*N.
    let sbits = tab[idx + 1].wrapping_add(top);
    // exp(x) = 2^(k/N) * exp(r) ~= scale + scale * (tail + exp(r) - 1).
    // Evaluation is optimized assuming superscalar pipelined execution.
    let r2 = r * r;
    // Without fma the worst case error is 0.25/N ulp larger.
    // Worst case error is less than 0.5+1.11/N+(abs poly error * 2^53) ulp.
    let tmp = tail + r + r2 * (C2 + r * C3) + r2 * r2 * (C4 + r * C5);
    if abstop == 0 {
        return specialcase(tmp, sbits, ki);
    }
    let scale = asdouble(sbits);
    // Note: tmp == 0 or |tmp| > 2^-200 and scale > 2^-739, so there is no
    // spurious underflow here even without fma.
    scale + scale * tmp
}

/// The table of [`exp`], for many calls in a loop.
static EXP_TABLE: [u64; 2 * N as usize] = EXP_TAB;

/// [`exp`] for loops: [`Exp::eval`] gives the same bits as [`exp`] (the
/// same code and the same table), with the table's address taken once, in
/// [`Exp::new`], instead of in every call.
///
/// Why: in [`exp`] the table's address is a link-time constant, which LLVM
/// folds into the offset of the two table loads. In the wasm-bindgen module
/// the data starts after the 1 MiB stack, so that offset is above 2^20, and
/// V8 on arm64 builds it with two instructions (`movz`, `movk`) and an add
/// for each load. With the address
/// held in a local (hidden from constant folding by [`core::hint::black_box`]
/// once per [`Exp::new`]) each call adds it to the index once and reads the
/// second word at offset 8.
#[derive(Clone, Copy, Debug)]
pub struct Exp(&'static [u64; 2 * N as usize]);

impl Exp {
    /// Takes the table's address.
    #[inline(never)]
    pub fn new() -> Self {
        Exp(core::hint::black_box(&EXP_TABLE))
    }

    /// `exp(x)`, bit for bit [`exp`]'s.
    #[inline(always)]
    pub fn eval(self, x: f64) -> f64 {
        exp_with(x, self.0)
    }
}

impl Default for Exp {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// musl groups the fourth-order term as `(r2 * r2) * (C4 + r * C5)`. For
    /// `2^-9 <= |x| < ln2/256` the reduction is trivial (k = 0, r = x, scale
    /// 1, tail 0), the partial sum before that term lies on the `2^-61` grid
    /// of `tmp`, so the grouping matters only where the term is within an
    /// ulp of a midpoint `(M + 1/2) 2^-61`, and then the result `1 + tmp`
    /// changes only where `tmp` is a midpoint of the result's grid. The term
    /// grows by about `2^-28` units per step of `x`, so each `M` is crossed
    /// at one place: bisecting for the 7.5 million crossings and testing the
    /// arguments beside them finds 1,707 that separate the groupings.
    /// On this one `r2 * (r2 * (C4 + r * C5))` gives
    /// `tmp` one ulp lower and the result one ulp lower: musl's is 0.5019 ulp
    /// from exp(x) (mpmath at 300 bits), the variant's 0.4981.
    #[test]
    fn the_fourth_order_term_is_grouped_as_musl() {
        let x = f64::from_bits(0x3f60_0053_4dcc_9a75);
        assert_eq!(exp(x).to_bits(), 0x3ff0_0802_2a11_1f2e);
        assert_eq!(Exp::new().eval(x).to_bits(), 0x3ff0_0802_2a11_1f2e);
    }

    #[test]
    fn the_thresholds_are_musls() {
        assert_eq!(TOP12_TINY, top12(f64::from_bits(0x3c90_0000_0000_0000)));
        assert_eq!(TOP12_512, top12(512.0));
        assert_eq!(TOP12_1024, top12(1024.0));
        assert_eq!(f64::from_bits(0x7f00_0000_0000_0000), 2f64.powi(1009));
        assert_eq!(f64::from_bits(0x0010_0000_0000_0000), f64::MIN_POSITIVE);
    }
}
