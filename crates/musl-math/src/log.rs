//! `log.c` of musl (Arm Limited's optimized-routines, MIT; Copyright (c)
//! 2018, Arm Limited), ported line for line, the path without FMA.

use crate::data::{LOG_LN2HI, LOG_LN2LO, LOG_POLY, LOG_POLY1, LOG_TAB, LOG_TAB2};
use crate::{asdouble, asuint64, divzero, invalid};

const LOG_TABLE_BITS: u32 = 7;
const N: u64 = 1 << LOG_TABLE_BITS;
const OFF: u64 = 0x3fe6_0000_0000_0000;
const A: [f64; 5] = LOG_POLY;
const B: [f64; 11] = LOG_POLY1;
/// `asuint64(1.0 - 0x1p-4)`.
const LO: u64 = 0x3fee_0000_0000_0000;
/// `asuint64(1.0 + 0x1.09p-4)`.
const HI: u64 = 0x3ff1_0900_0000_0000;

/// Top 16 bits of a double.
#[inline(always)]
fn top16(x: f64) -> u32 {
    (asuint64(x) >> 48) as u32
}

/// `log(x)`: musl's, bit for bit.
pub fn log(x: f64) -> f64 {
    let mut ix = asuint64(x);
    let top = top16(x);
    if ix.wrapping_sub(LO) < HI - LO {
        // Handle close to 1.0 inputs separately.
        // Fix sign of zero with downward rounding when x==1 (WANT_ROUNDING).
        if ix == asuint64(1.0) {
            return 0.0;
        }
        let r = x - 1.0;
        let r2 = r * r;
        let r3 = r * r2;
        let mut y = r3
            * (B[1]
                + r * B[2]
                + r2 * B[3]
                + r3 * (B[4]
                    + r * B[5]
                    + r2 * B[6]
                    + r3 * (B[7] + r * B[8] + r2 * B[9] + r3 * B[10])));
        // Worst-case error is around 0.507 ULP.
        let mut w = r * f64::from_bits(0x41a0_0000_0000_0000); // 0x1p27
        let rhi = r + w - w;
        let rlo = r - rhi;
        w = rhi * rhi * B[0]; // B[0] == -0.5.
        let hi = r + w;
        let mut lo = r - hi + w;
        lo += B[0] * rlo * (rhi + r);
        y += lo;
        y += hi;
        return y;
    }
    if top.wrapping_sub(0x0010) >= 0x7ff0 - 0x0010 {
        // x < 0x1p-1022 or inf or nan.
        if ix.wrapping_mul(2) == 0 {
            return divzero(1);
        }
        if ix == asuint64(f64::INFINITY) {
            // log(inf) == inf.
            return x;
        }
        if (top & 0x8000) != 0 || (top & 0x7ff0) == 0x7ff0 {
            return invalid(x);
        }
        // x is subnormal, normalize it.
        ix = asuint64(x * f64::from_bits(0x4330_0000_0000_0000)); // 0x1p52
        ix = ix.wrapping_sub(52u64 << 52);
    }

    // x = 2^k z; where z is in range [OFF,2*OFF) and exact.
    // The range is split into N subintervals.
    // The ith subinterval contains z and c is near its center.
    let tmp = ix.wrapping_sub(OFF);
    let i = ((tmp >> (52 - LOG_TABLE_BITS)) % N) as usize;
    let k = ((tmp as i64) >> 52) as i32; // arithmetic shift
    let iz = ix.wrapping_sub(tmp & (0xfffu64 << 52));
    let (invc, logc) = LOG_TAB[i];
    let z = asdouble(iz);

    // log(x) = log1p(z/c-1) + log(c) + k*Ln2.
    // r ~= z/c - 1, |r| < 1/(2*N).
    // Without __FP_FAST_FMA; rounding error: 0x1p-55/N + 0x1p-66.
    let (chi, clo) = LOG_TAB2[i];
    let r = (z - chi - clo) * invc;
    let kd = f64::from(k);

    // hi + lo = r + log(c) + k*Ln2.
    let w = kd * LOG_LN2HI + logc;
    let hi = w + r;
    let lo = w - hi + r + kd * LOG_LN2LO;

    // log(x) = lo + (log1p(r) - r) + hi.
    let r2 = r * r; // rounding error: 0x1p-54/N^2.
                    // Worst case error if |y| > 0x1p-5:
                    // 0.5 + 4.13/N + abs-poly-error*2^57 ULP (+ 0.002 ULP without fma)
                    // Worst case error if |y| > 0x1p-4:
                    // 0.5 + 2.06/N + abs-poly-error*2^56 ULP (+ 0.001 ULP without fma).
    lo + r2 * A[0] + r * r2 * (A[1] + r * A[2] + r2 * (A[3] + r * A[4])) + hi
}

#[cfg(test)]
mod tests {
    use super::*;

    /// musl sums the low part left to right: `lo + r2 * A[0] + r * r2 *
    /// (...) + hi`. On this argument the grouping `lo + (r2 * A[0] + ...) +
    /// hi` rounds the other way:
    /// musl's result is 0.503 ulp from log(x), the variant's 0.497.
    #[test]
    fn the_low_part_is_summed_left_to_right() {
        let x = f64::from_bits(0x3ff6_8395_977c_4424);
        assert_eq!(log(x).to_bits(), 0x3fd5_dbee_f972_ff78);
    }

    #[test]
    fn the_constants_are_musls() {
        assert_eq!(LO, asuint64(1.0 - 2f64.powi(-4)));
        assert_eq!(HI, asuint64(1.0 + (1.0 + 9.0 / 256.0) * 2f64.powi(-4)));
        assert_eq!(f64::from_bits(0x41a0_0000_0000_0000), 2f64.powi(27));
        assert_eq!(B[0], -0.5);
    }
}
