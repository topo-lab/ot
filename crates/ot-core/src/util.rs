//! Small numeric helpers shared by the solvers.

use crate::OtError;

/// Check that all weights are finite and non-negative, and non-empty, with a
/// positive total that is finite too (`[1e308, 1e308]` sums to `∞`). Out of
/// line, as are `check_tolerance` and `check_balanced`: inlined at every call
/// site the three cost 2.9 KB of wasm (a call or two per solve: no change in
/// the size sweep's timings).
#[inline(never)]
pub fn check_weights(w: &[f64], what: &'static str) -> Result<f64, OtError> {
    if w.is_empty() {
        return Err(OtError::Empty(what));
    }
    let mut s = 0.0;
    for &x in w {
        if !(x >= 0.0) || !x.is_finite() {
            return Err(OtError::InvalidWeights(what));
        }
        s += x;
    }
    if !(s > 0.0 && s.is_finite()) {
        return Err(OtError::InvalidWeights(what));
    }
    Ok(s)
}

/// A stopping tolerance may be zero (a fixed-budget run) but must be finite:
/// NaN never stops an iteration and `∞` stops it at once.
#[inline(never)]
pub fn check_tolerance(tol: f64) -> Result<(), OtError> {
    if !(tol >= 0.0 && tol.is_finite()) {
        return Err(OtError::InvalidParameter {
            name: "tol",
            value: tol,
            valid: "finite and non-negative",
        });
    }
    Ok(())
}

/// `n · m`, the length of a row-major `n × m` matrix, in `u64`: exact where
/// `usize` has 32 bits (wasm32, on which `n · m` in `usize` wraps), and
/// saturating at `u64::MAX` where it has 64.
#[inline]
pub fn matrix_len(n: usize, m: usize) -> u64 {
    (n as u64).saturating_mul(m as u64)
}

/// Check a cost matrix is finite and has the right shape.
pub fn check_cost(c: &[f64], n: usize, m: usize) -> Result<(), OtError> {
    let expected = matrix_len(n, m);
    if c.len() as u64 != expected {
        return Err(OtError::Shape {
            expected,
            got: c.len(),
            what: "cost",
        });
    }
    // x·0 is 0 for a finite x and NaN otherwise; four independent lanes
    // vectorise (a short-circuiting scan does not)
    let mut z = [0.0f64; 4];
    let mut ch = c.chunks_exact(4);
    for q in &mut ch {
        for l in 0..4 {
            z[l] += q[l] * 0.0;
        }
    }
    let tail = ch.remainder().iter().fold(0.0, |t, &x| t + x * 0.0);
    if (z[0] + z[1] + z[2] + z[3] + tail).is_nan() {
        return Err(OtError::InvalidCost);
    }
    Ok(())
}

/// Relative mass-balance tolerance for balanced solvers.
pub const MASS_TOL: f64 = 1e-9;

/// Check `sum(a) ≈ sum(b)`.
#[inline(never)]
pub fn check_balanced(sum_a: f64, sum_b: f64) -> Result<(), OtError> {
    // Divide by the positive larger total. A tolerance in mass units can
    // underflow or round to a whole subnormal step.
    if (sum_a - sum_b).abs() / sum_a.max(sum_b) > MASS_TOL {
        return Err(OtError::MassMismatch { sum_a, sum_b });
    }
    Ok(())
}

/// Sorts `(key, index)` pairs by key, ties by index (so the order equals a
/// stable sort of the indices by key). One shared instantiation keeps the
/// wasm small.
pub(crate) fn sort_pairs(v: &mut [(f64, usize)]) {
    v.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
}

/// `ln(x)` with `ln(0) = -inf` (no NaN for zero weights).
#[inline]
pub fn safe_ln(x: f64) -> f64 {
    if x > 0.0 {
        x.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// Maximum absolute value of a slice (0 for empty).
#[inline]
pub fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, &x| m.max(x.abs()))
}

/// `(min(v), max(v))`, `(0, 0)` for an empty slice: one pass gives both the
/// spread `max − min` and `max |v| = max(−min, max)`.
pub fn range(v: &[f64]) -> (f64, f64) {
    let (lo, hi) = v
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
            (lo.min(x), hi.max(x))
        });
    if hi >= lo {
        (lo, hi)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_of_values() {
        assert_eq!(range(&[]), (0.0, 0.0));
        assert_eq!(range(&[3.0]), (3.0, 3.0));
        assert_eq!(range(&[-1.0, 4.0, 2.0]), (-1.0, 4.0));
    }

    #[test]
    fn weight_and_cost_checks() {
        assert_eq!(check_weights(&[], "a"), Err(OtError::Empty("a")));
        assert_eq!(
            check_weights(&[1.0, -1.0], "a"),
            Err(OtError::InvalidWeights("a"))
        );
        assert_eq!(
            check_weights(&[f64::NAN], "a"),
            Err(OtError::InvalidWeights("a"))
        );
        assert_eq!(
            check_weights(&[f64::INFINITY], "a"),
            Err(OtError::InvalidWeights("a"))
        );
        assert_eq!(
            check_weights(&[0.0, 0.0], "a"),
            Err(OtError::InvalidWeights("a"))
        );
        assert_eq!(check_weights(&[0.0, 2.0], "a"), Ok(2.0));
        // finite entries whose total overflows
        assert_eq!(
            check_weights(&[1e308, 1e308], "a"),
            Err(OtError::InvalidWeights("a"))
        );
        assert_eq!(check_tolerance(0.0), Ok(()));
        for tol in [-1e-12, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                check_tolerance(tol),
                Err(OtError::InvalidParameter { name: "tol", .. })
            ));
        }
        assert_eq!(
            check_cost(&[1.0], 1, 2),
            Err(OtError::Shape {
                expected: 2,
                got: 1,
                what: "cost"
            })
        );
        assert_eq!(
            check_cost(&[1.0, f64::NAN], 1, 2),
            Err(OtError::InvalidCost)
        );
        assert_eq!(check_cost(&[1.0, 2.0], 1, 2), Ok(()));
        // 65536 · 65536 = 2³² wraps to 0 in a 32-bit usize; the check does not
        assert_eq!(
            check_cost(&[], 65536, 65536),
            Err(OtError::Shape {
                expected: 1 << 32,
                got: 0,
                what: "cost"
            })
        );
        assert_eq!(matrix_len(usize::MAX, usize::MAX), u64::MAX);
        assert!(check_balanced(1.0, 1.0 + 1e-12).is_ok());
        assert!(check_balanced(1.0, 1.1).is_err());
        assert_eq!(safe_ln(0.0), f64::NEG_INFINITY);
        assert_eq!(max_abs(&[]), 0.0);
        assert_eq!(max_abs(&[-3.0, 2.0]), 3.0);
        let mut v = [(2.0, 0), (1.0, 3), (2.0, 1), (-0.0, 2), (0.0, 4)];
        sort_pairs(&mut v);
        assert_eq!(v, [(-0.0, 2), (0.0, 4), (1.0, 3), (2.0, 0), (2.0, 1)]);
    }
}
