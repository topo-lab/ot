//! Small numeric helpers shared by the solvers.

use crate::OtError;

/// Check that all weights are finite and non-negative, and non-empty.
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
    if s <= 0.0 {
        return Err(OtError::InvalidWeights(what));
    }
    Ok(s)
}

/// Check a cost matrix is finite and has the right shape.
pub fn check_cost(c: &[f64], n: usize, m: usize) -> Result<(), OtError> {
    if c.len() != n * m {
        return Err(OtError::Shape {
            expected: n * m,
            got: c.len(),
            what: "cost",
        });
    }
    if c.iter().any(|x| !x.is_finite()) {
        return Err(OtError::InvalidCost);
    }
    Ok(())
}

/// Relative mass-balance tolerance for balanced solvers.
pub const MASS_TOL: f64 = 1e-9;

/// Check `sum(a) ≈ sum(b)`.
pub fn check_balanced(sum_a: f64, sum_b: f64) -> Result<(), OtError> {
    let scale = sum_a.abs().max(sum_b.abs()).max(1e-300);
    if (sum_a - sum_b).abs() > MASS_TOL * scale {
        return Err(OtError::MassMismatch { sum_a, sum_b });
    }
    Ok(())
}

/// Numerically stable log-sum-exp over a slice. Returns `-inf` for empty input.
#[inline]
pub fn logsumexp(v: &[f64]) -> f64 {
    let mut mx = f64::NEG_INFINITY;
    for &x in v {
        if x > mx {
            mx = x;
        }
    }
    if mx == f64::NEG_INFINITY {
        return mx;
    }
    let mut s = 0.0;
    for &x in v {
        s += (x - mx).exp();
    }
    mx + s.ln()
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
