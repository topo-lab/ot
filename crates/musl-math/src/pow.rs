//! `pow.c` of musl (Arm Limited's optimized-routines, MIT; Copyright (c)
//! 2018, Arm Limited), ported line for line, the path without FMA.
//! Worst-case error 0.54 ulp (`ulperr_exp + 1024*Ln2*relerr_log*2^53`;
//! `relerr_log` 1.5 * 2^-68 and `ulperr_exp` 0.511 ulp without FMA).

use crate::data::{
    EXP_INVLN2N, EXP_NEGLN2HIN, EXP_NEGLN2LON, EXP_SHIFT, EXP_TAB, POW_LN2HI, POW_LN2LO, POW_POLY,
    POW_TAB,
};
use crate::exp::{C2, C3, C4, C5, EXP_TABLE_BITS, N as EXP_N, TOP12_1024, TOP12_512, TOP12_TINY};
use crate::{asdouble, asuint64, invalid, oflow, top12, uflow};

const POW_LOG_TABLE_BITS: u32 = 7;
const N: u64 = 1 << POW_LOG_TABLE_BITS;
const OFF: u64 = 0x3fe6_9555_0000_0000;
const A: [f64; 7] = POW_POLY;
const SIGN_BIAS: u32 = 0x800 << EXP_TABLE_BITS;
const ONE: u64 = 0x3ff0_0000_0000_0000;
const INF: u64 = 0x7ff0_0000_0000_0000;

/// Compute `y + tail = log(x)` where the rounded result is `y` and `tail`
/// has about additional 15 bits precision. `ix` is the bit representation
/// of `x`, but normalized in the subnormal range using the sign bit for the
/// exponent.
#[inline(always)]
fn log_inline(ix: u64) -> (f64, f64) {
    // x = 2^k z; where z is in range [OFF,2*OFF) and exact.
    // The range is split into N subintervals.
    // The ith subinterval contains z and c is near its center.
    let tmp = ix.wrapping_sub(OFF);
    let i = ((tmp >> (52 - POW_LOG_TABLE_BITS)) % N) as usize;
    let k = ((tmp as i64) >> 52) as i32; // arithmetic shift
    let iz = ix.wrapping_sub(tmp & (0xfffu64 << 52));
    let z = asdouble(iz);
    let kd = f64::from(k);

    // log(x) = k*Ln2 + log(c) + log1p(z/c-1).
    let (invc, logc, logctail) = POW_TAB[i];

    // Note: 1/c is j/N or j/N/2 where j is an integer in [N,2N) and
    // |z/c - 1| < 1/N, so r = z/c - 1 is exactly representible.
    // Split z such that rhi, rlo and rhi*rhi are exact and |rlo| <= |r|
    // (the path without __FP_FAST_FMA).
    let zhi = asdouble(iz.wrapping_add(1u64 << 31) & (u64::MAX << 32));
    let zlo = z - zhi;
    let rhi = zhi * invc - 1.0;
    let rlo = zlo * invc;
    let r = rhi + rlo;

    // k*Ln2 + log(c) + r.
    let t1 = kd * POW_LN2HI + logc;
    let t2 = t1 + r;
    let lo1 = kd * POW_LN2LO + logctail;
    let lo2 = t1 - t2 + r;

    // Evaluation is optimized assuming superscalar pipelined execution.
    let ar = A[0] * r; // A[0] = -0.5.
    let ar2 = r * ar;
    let ar3 = r * ar2;
    // k*Ln2 + log(c) + r + A[0]*r*r (without __FP_FAST_FMA).
    let arhi = A[0] * rhi;
    let arhi2 = rhi * arhi;
    let hi = t2 + arhi2;
    let lo3 = rlo * (ar + arhi);
    let lo4 = t2 - hi + arhi2;
    // p = log1p(r) - r - A[0]*r*r.
    let p = ar3 * (A[1] + r * A[2] + ar2 * (A[3] + r * A[4] + ar2 * (A[5] + r * A[6])));
    let lo = lo1 + lo2 + lo3 + lo4 + p;
    let y = hi + lo;
    let tail = hi - y + lo;
    (y, tail)
}

/// Handle cases that may overflow or underflow when computing the result
/// that is `scale * (1 + tmp)` without intermediate rounding (see
/// `exp::specialcase`); here `sbits` is the signed scale.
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
    // Note: sbits is signed scale.
    let scale = asdouble(sbits);
    let mut y = scale + scale * tmp;
    if y.abs() < 1.0 {
        // Round y to the right precision before scaling it into the
        // subnormal range to avoid double rounding.
        let one = if y < 0.0 { -1.0 } else { 1.0 };
        let mut lo = scale - y + scale * tmp;
        let hi = one + y;
        lo = one - hi + y + lo;
        y = (hi + lo) - one;
        // Fix the sign of 0.
        if y == 0.0 {
            y = asdouble(sbits & 0x8000_0000_0000_0000);
        }
        // (The underflow exception is not modelled.)
    }
    f64::from_bits(0x0010_0000_0000_0000) * y // 0x1p-1022
}

/// Computes `sign*exp(x+xtail)` where `|xtail| < 2^-8/N` and
/// `|xtail| <= |x|`. The `sign_bias` argument is `SIGN_BIAS` or 0 and sets
/// the sign to -1 or 1.
#[inline(always)]
fn exp_inline(x: f64, xtail: f64, sign_bias: u32) -> f64 {
    let mut abstop = top12(x) & 0x7ff;
    if abstop.wrapping_sub(TOP12_TINY) >= TOP12_512 - TOP12_TINY {
        if abstop.wrapping_sub(TOP12_TINY) >= 0x8000_0000 {
            // Avoid spurious underflow for tiny x. Note: 0 is common input.
            let one = 1.0 + x; // WANT_ROUNDING
            return if sign_bias != 0 { -one } else { one };
        }
        if abstop >= TOP12_1024 {
            // Note: inf and nan are already handled.
            return if asuint64(x) >> 63 != 0 {
                uflow(sign_bias)
            } else {
                oflow(sign_bias)
            };
        }
        // Large x is special cased below.
        abstop = 0;
    }

    // exp(x) = 2^(k/N) * exp(r), with exp(r) in [2^(-1/2N),2^(1/2N)].
    // x = ln2/N*k + r, with int k and r in [-ln2/2N, ln2/2N].
    let z = EXP_INVLN2N * x;
    // z - kd is in [-1, 1] in non-nearest rounding modes.
    let mut kd = z + EXP_SHIFT;
    let ki = asuint64(kd);
    kd -= EXP_SHIFT;
    let mut r = x + kd * EXP_NEGLN2HIN + kd * EXP_NEGLN2LON;
    // The code assumes 2^-200 < |xtail| < 2^-8/N.
    r += xtail;
    // 2^(k/N) ~= scale * (1 + tail).
    let idx = (2 * (ki % EXP_N)) as usize;
    let top = ki.wrapping_add(u64::from(sign_bias)) << (52 - EXP_TABLE_BITS);
    let tail = asdouble(EXP_TAB[idx]);
    // This is only a valid scale when -1023*N < k < 1024*N.
    let sbits = EXP_TAB[idx + 1].wrapping_add(top);
    // exp(x) = 2^(k/N) * exp(r) ~= scale + scale * (tail + exp(r) - 1).
    let r2 = r * r;
    let tmp = tail + r + r2 * (C2 + r * C3) + r2 * r2 * (C4 + r * C5);
    if abstop == 0 {
        return specialcase(tmp, sbits, ki);
    }
    let scale = asdouble(sbits);
    // Note: tmp == 0 or |tmp| > 2^-200 and scale > 2^-739, so there is no
    // spurious underflow here even without fma.
    scale + scale * tmp
}

/// Returns 0 if not int, 1 if odd int, 2 if even int. The argument is the
/// bit representation of a non-zero finite floating-point value.
#[inline(always)]
fn checkint(iy: u64) -> i32 {
    let e = ((iy >> 52) & 0x7ff) as i32;
    if e < 0x3ff {
        return 0;
    }
    if e > 0x3ff + 52 {
        return 2;
    }
    if iy & ((1u64 << (0x3ff + 52 - e)) - 1) != 0 {
        return 0;
    }
    if iy & (1u64 << (0x3ff + 52 - e)) != 0 {
        return 1;
    }
    2
}

/// True if `i` is the bit representation of 0, infinity or nan.
#[inline(always)]
fn zeroinfnan(i: u64) -> bool {
    (2u64.wrapping_mul(i)).wrapping_sub(1) >= (2 * INF).wrapping_sub(1)
}

/// `pow(x, y)`: musl's, bit for bit.
pub fn pow(x: f64, y: f64) -> f64 {
    let mut sign_bias = 0;
    let mut ix = asuint64(x);
    let iy = asuint64(y);
    let mut topx = top12(x);
    let topy = top12(y);
    if topx.wrapping_sub(0x001) >= 0x7ff - 0x001
        || (topy & 0x7ff).wrapping_sub(0x3be) >= 0x43e - 0x3be
    {
        // Note: if |y| > 1075 * ln2 * 2^53 ~= 0x1.749p62 then pow(x,y) =
        // inf/0 and if |y| < 2^-54 / 1075 ~= 0x1.e7b6p-65 then pow(x,y) =
        // +-1.
        // Special cases: (x < 0x1p-126 or inf or nan) or
        // (|y| < 0x1p-65 or |y| >= 0x1p63 or nan).
        if zeroinfnan(iy) {
            if 2u64.wrapping_mul(iy) == 0 {
                return 1.0; // issignaling_inline(x) is 0
            }
            if ix == ONE {
                return 1.0; // issignaling_inline(y) is 0
            }
            if 2u64.wrapping_mul(ix) > 2 * INF || 2u64.wrapping_mul(iy) > 2 * INF {
                return x + y;
            }
            if 2u64.wrapping_mul(ix) == 2 * ONE {
                return 1.0;
            }
            if (2u64.wrapping_mul(ix) < 2 * ONE) == (iy >> 63 == 0) {
                return 0.0; // |x|<1 && y==inf or |x|>1 && y==-inf.
            }
            return y * y;
        }
        if zeroinfnan(ix) {
            let mut x2 = x * x;
            if ix >> 63 != 0 && checkint(iy) == 1 {
                x2 = -x2;
            }
            return if iy >> 63 != 0 { 1.0 / x2 } else { x2 };
        }
        // Here x and y are non-zero finite.
        if ix >> 63 != 0 {
            // Finite x < 0.
            let yint = checkint(iy);
            if yint == 0 {
                return invalid(x);
            }
            if yint == 1 {
                sign_bias = SIGN_BIAS;
            }
            ix &= 0x7fff_ffff_ffff_ffff;
            topx &= 0x7ff;
        }
        if (topy & 0x7ff).wrapping_sub(0x3be) >= 0x43e - 0x3be {
            // Note: sign_bias == 0 here because y is not odd.
            if ix == ONE {
                return 1.0;
            }
            if (topy & 0x7ff) < 0x3be {
                // |y| < 2^-65, x^y ~= 1 + y*log(x) (WANT_ROUNDING).
                return if ix > ONE { 1.0 + y } else { 1.0 - y };
            }
            return if (ix > ONE) == (topy < 0x800) {
                oflow(0)
            } else {
                uflow(0)
            };
        }
        if topx == 0 {
            // Normalize subnormal x so exponent becomes negative.
            ix = asuint64(x * f64::from_bits(0x4330_0000_0000_0000)); // 0x1p52
            ix &= 0x7fff_ffff_ffff_ffff;
            ix = ix.wrapping_sub(52u64 << 52);
        }
    }

    let (hi, lo) = log_inline(ix);
    // Without __FP_FAST_FMA.
    let yhi = asdouble(iy & (u64::MAX << 27));
    let ylo = y - yhi;
    let lhi = asdouble(asuint64(hi) & (u64::MAX << 27));
    let llo = hi - lhi + lo;
    let ehi = yhi * lhi;
    let elo = ylo * lhi + y * llo; // |elo| < |ehi| * 2^-25.
    exp_inline(ehi, elo, sign_bias)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// musl sums log's low part as `lo1 + lo2 + lo3 + lo4 + p`. `lo2` and
    /// `lo4` are rounding errors of `t2` and `hi`, multiples of `ulp(arhi2)`
    /// (`arhi2 = -rhi^2 / 2` is exact), and `lo` is far smaller than `hi`, so
    /// `lo4` lies on `lo`'s grid and adding it before or after `p` gives the
    /// same bits, except where `S + p` and `S + p + lo4` (`S = lo1 + lo2 +
    /// lo3`) lie on either side of a power of two and the order rounds twice.
    /// `lo` is a smooth function of `x` (mostly `p`, about `r^3 / 3`), so the
    /// arguments are found by bisecting for the `x` where `lo` crosses
    /// `+-2^-26 ... 2^-28` (here `lo` is `2^-26` less 2.6e-18), then `y`, which
    /// is free, among the 2^19 doubles below `+-700 / ln x`, where the tail's
    /// change reaches the exponent most strongly: 5 to 10 of them separate
    /// the orders for every such `x`. The variant
    /// `lo1 + lo2 + lo3 + p + lo4` gives `tail` 1.65e-24 higher and the result
    /// one ulp higher: musl's is 0.4987 ulp from x^y (mpmath at 400 bits), the
    /// variant's 0.5013.
    #[test]
    fn the_low_part_adds_lo4_before_p() {
        let x = f64::from_bits(0x4000_2ee0_f746_98e1);
        let y = f64::from_bits(0x408f_0c97_d56e_695d);
        assert_eq!(pow(x, y).to_bits(), 0x7f0d_945d_f451_011d);
    }

    #[test]
    fn the_constants_are_musls() {
        assert_eq!(f64::from_bits(0x4330_0000_0000_0000), 2f64.powi(52));
        assert_eq!(A[0], -0.5);
        assert_eq!(SIGN_BIAS, 0x40000);
        assert!(zeroinfnan(0) && zeroinfnan(INF) && zeroinfnan(0x7ff8_0000_0000_0000));
        assert!(zeroinfnan(1 << 63) && !zeroinfnan(1) && !zeroinfnan(ONE));
        assert_eq!(checkint(asuint64(3.0)), 1);
        assert_eq!(checkint(asuint64(4.0)), 2);
        assert_eq!(checkint(asuint64(0.5)), 0);
        assert_eq!(checkint(asuint64(2f64.powi(60))), 2);
    }
}
