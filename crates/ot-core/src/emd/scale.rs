//! Binary scaling for exact transport. The assignment and simplex paths
//! use the same units, including when an assignment falls back to the tree.

use super::{exponent, scale2, EmdSparse};
use crate::OtError;

pub(crate) const RANGE: OtError = OtError::Unrepresentable(
    "exact transport exceeds floating-point range. Rescale the costs or weights.",
);

#[inline]
pub(super) fn finite(x: f64) -> Result<f64, OtError> {
    x.is_finite().then_some(x).ok_or(RANGE)
}

/// Power of two to remove from a number. Keep ordinary inputs unchanged.
/// A matrix with a large exponent spread may have no common scale that
/// puts its largest entry near one. Never round away the smaller entries.
pub(crate) fn shift(max: f64, entries: impl Iterator<Item = f64>) -> i32 {
    if max == 0.0 {
        return 0;
    }
    let k = exponent(max);
    if (-450..=450).contains(&k) {
        return 0;
    }
    if k < 0 {
        return k;
    }
    entries.filter(|x| *x != 0.0).fold(k, |limit, x| {
        // Number of trailing zeros of |x| in units of the smallest
        // subnormal, including the implicit leading bit of a normal.
        let bits = x.abs().to_bits();
        let exp = (bits >> 52) as i32;
        let zeros = (bits.trailing_zeros() as i32).min(52);
        limit.min((exp - 1).max(0) + zeros)
    })
}

/// The only infinite entries admitted here are unpriced diagram pairs.
/// Leave these sentinels alone when changing units.
pub(super) fn costs<'a>(c: &'a [f64], buf: &'a mut Vec<f64>) -> (&'a [f64], i32) {
    let max = c
        .iter()
        .filter(|x| x.is_finite())
        .fold(0.0_f64, |a, x| a.max(x.abs()));
    let k = shift(max, c.iter().copied());
    if k == 0 {
        (c, k)
    } else {
        buf.clear();
        buf.extend(c.iter().map(|&x| scale2(x, -k)));
        (buf, k)
    }
}

/// Weights need their own scale. Otherwise normalizing a tiny cost can
/// overflow a product with a large weight (and conversely).
pub(crate) fn mass_shift(mass: f64) -> i32 {
    let k = exponent(mass);
    if (-450..=450).contains(&k) {
        0
    } else {
        k
    }
}

/// Restore the units only after the last sum. For the objective use the
/// costs on the support, so a distant, unused arc cannot force the cost
/// of a small shipment to underflow. Keep the original row-major order.
pub(super) fn finish(r: &mut EmdSparse, costs: &[f64], k: i32) -> Result<(), OtError> {
    let mk = mass_shift(r.mass.iter().sum());
    let used = r.support.iter().map(|&e| costs[e]);
    let max = used.clone().fold(0.0_f64, |a, x| a.max(x.abs()));
    let ck = shift(max, used);
    let mut sum = 0.0;
    for (&e, &p) in r.support.iter().zip(&r.mass) {
        sum += scale2(p, -mk) * scale2(costs[e], -ck);
    }
    r.cost = finite(scale2(sum, k + ck + mk))?;
    if r.cost == 0.0 && sum != 0.0 {
        return Err(RANGE);
    }
    for x in r.u.iter_mut().chain(&mut r.v) {
        *x = finite(scale2(*x, k))?;
    }
    Ok(())
}
