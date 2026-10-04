//! Error type shared by all solvers.

use core::fmt;

/// Errors returned by ot-core solvers. Solvers never panic on bad input.
#[derive(Clone, Debug, PartialEq)]
pub enum OtError {
    /// A slice had the wrong length.
    Shape {
        /// Expected length.
        expected: usize,
        /// Actual length.
        got: usize,
        /// Which argument.
        what: &'static str,
    },
    /// Empty input.
    Empty(&'static str),
    /// A weight vector contains negative, NaN or infinite entries.
    InvalidWeights(&'static str),
    /// Cost matrix contains NaN or infinite entries.
    InvalidCost,
    /// Balanced solvers require equal total mass (after the tolerance).
    MassMismatch {
        /// Sum of the source weights.
        sum_a: f64,
        /// Sum of the target weights.
        sum_b: f64,
    },
    /// A parameter is out of range (name, value).
    InvalidParameter(&'static str, f64),
    /// The exact solver hit its pivot limit before optimality.
    IterationLimit,
    /// The problem is infeasible. Not returned since 2026-10-05: the exact
    /// solver starts from a feasible basis.
    Infeasible,
    /// A persistence diagram has an odd length or a point that is not
    /// `birth ≤ death` (NaN, `death < birth`, `birth = +∞` or `death = −∞`).
    InvalidDiagram(&'static str),
}

impl fmt::Display for OtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OtError::Shape {
                expected,
                got,
                what,
            } => {
                write!(f, "{what}: expected length {expected}, got {got}")
            }
            OtError::Empty(what) => write!(f, "{what} is empty"),
            OtError::InvalidWeights(what) => {
                write!(f, "{what}: weights must be finite and non-negative")
            }
            OtError::InvalidCost => write!(f, "cost matrix must be finite"),
            OtError::MassMismatch { sum_a, sum_b } => {
                write!(
                    f,
                    "balanced OT needs equal mass: sum(a)={sum_a}, sum(b)={sum_b}"
                )
            }
            OtError::InvalidParameter(name, v) => write!(f, "invalid parameter {name}={v}"),
            OtError::IterationLimit => write!(f, "iteration limit reached before optimality"),
            OtError::Infeasible => write!(f, "problem is infeasible"),
            OtError::InvalidDiagram(what) => write!(
                f,
                "{what}: diagram points need birth <= death, no NaN, birth < +inf and death > -inf"
            ),
        }
    }
}

impl std::error::Error for OtError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_covers_every_variant() {
        let cases: Vec<(OtError, &str)> = vec![
            (
                OtError::Shape {
                    expected: 4,
                    got: 3,
                    what: "cost",
                },
                "cost: expected length 4, got 3",
            ),
            (OtError::Empty("a"), "a is empty"),
            (
                OtError::InvalidWeights("b"),
                "b: weights must be finite and non-negative",
            ),
            (OtError::InvalidCost, "cost matrix must be finite"),
            (
                OtError::MassMismatch {
                    sum_a: 1.0,
                    sum_b: 2.0,
                },
                "balanced OT needs equal mass: sum(a)=1, sum(b)=2",
            ),
            (
                OtError::InvalidParameter("reg", 0.0),
                "invalid parameter reg=0",
            ),
            (
                OtError::IterationLimit,
                "iteration limit reached before optimality",
            ),
            (OtError::Infeasible, "problem is infeasible"),
            (
                OtError::InvalidDiagram("dgm1"),
                "dgm1: diagram points need birth <= death, no NaN, birth < +inf and death > -inf",
            ),
        ];
        for (e, msg) in cases {
            assert_eq!(e.to_string(), msg);
            let _: &dyn std::error::Error = &e;
        }
    }
}
