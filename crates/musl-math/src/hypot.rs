//! `hypot.c` of musl (MIT), ported line for line, for
//! `FLT_EVAL_METHOD` 0 (`double_t` is `double`, so `SPLIT` is `2^27 + 1`
//! and a scale of `2^±700`).

/// `0x1p27 + 1`.
const SPLIT: f64 = 134_217_729.0;

/// `x²` as `hi + lo`, exactly (Dekker's split).
#[inline(always)]
fn sq(x: f64) -> (f64, f64) {
    let xc = x * SPLIT;
    let xh = x - xc + xc;
    let xl = x - xh;
    let hi = x * x;
    let lo = xh * xh - hi + 2.0 * xh * xl + xl * xl;
    (hi, lo)
}

/// `hypot(x, y)`: musl's, bit for bit. Not correctly rounded: about 1 ulp
/// from the exact value on some arguments (Rust's own `f64::hypot` on
/// `wasm32-unknown-unknown` is closer on those).
pub fn hypot(x: f64, y: f64) -> f64 {
    let mut ux = x.to_bits();
    let mut uy = y.to_bits();

    // arrange |x| >= |y|
    ux &= u64::MAX >> 1;
    uy &= u64::MAX >> 1;
    if ux < uy {
        core::mem::swap(&mut ux, &mut uy);
    }

    // special cases
    let ex = (ux >> 52) as i32;
    let ey = (uy >> 52) as i32;
    let mut x = f64::from_bits(ux);
    let mut y = f64::from_bits(uy);
    // note: hypot(inf,nan) == inf
    if ey == 0x7ff {
        return y;
    }
    if ex == 0x7ff || uy == 0 {
        return x;
    }
    // note: hypot(x,y) ~= x + y*y/x/2 with inexact for small y/x
    // 64 difference is enough for ld80 double_t
    if ex - ey > 64 {
        return x + y;
    }

    // precise sqrt argument in nearest rounding mode without overflow
    // xh*xh must not overflow and xl*xl must not underflow in sq
    let mut z = 1.0;
    if ex > 0x3ff + 510 {
        z = f64::from_bits(0x6bb0_0000_0000_0000); // 0x1p700
        x *= f64::from_bits(0x1430_0000_0000_0000); // 0x1p-700
        y *= f64::from_bits(0x1430_0000_0000_0000);
    } else if ey < 0x3ff - 450 {
        z = f64::from_bits(0x1430_0000_0000_0000);
        x *= f64::from_bits(0x6bb0_0000_0000_0000);
        y *= f64::from_bits(0x6bb0_0000_0000_0000);
    }
    let (hx, lx) = sq(x);
    let (hy, ly) = sq(y);
    z * (ly + lx + hy + hx).sqrt()
}

#[cfg(test)]
mod tests {
    /// `sq`'s low part is musl's left-to-right sum, exact by Dekker's
    /// argument. Grouping it as `xh * xh - hi + (2 * xh * xl + xl * xl)`
    /// rounds the inner sum, and on this pair the
    /// result moves by one ulp: musl's is 0.490 ulp from the exact value,
    /// the variant's 0.510 (found in a few 10^9 random pairs).
    #[test]
    fn the_square_low_part_is_summed_left_to_right() {
        let x = f64::from_bits(0x3ffd_be3d_c328_9bef);
        let y = f64::from_bits(0x3e83_1793_3c0f_6024);
        assert_eq!(super::hypot(x, y).to_bits(), 0x3ffd_be3d_c328_9c08);
        assert_eq!(super::hypot(y, -x).to_bits(), 0x3ffd_be3d_c328_9c08);
    }

    #[test]
    fn the_scales_are_two_to_the_700() {
        assert_eq!(f64::from_bits(0x6bb0_0000_0000_0000), 2f64.powi(700));
        assert_eq!(f64::from_bits(0x1430_0000_0000_0000), 2f64.powi(-700));
        assert_eq!(super::SPLIT, 2f64.powi(27) + 1.0);
    }
}
