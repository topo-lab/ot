//! Error type shared by all solvers.

use core::fmt;

/// Errors returned by ot-core solvers. Solvers never panic on bad input.
#[derive(Clone, Debug, PartialEq)]
pub enum OtError {
    /// A buffer could not be reserved; no partially built result is returned.
    Allocation {
        /// The structure being allocated.
        phase: &'static str,
        /// Requested capacity in bytes (saturated on size overflow).
        requested_bytes: usize,
    },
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

impl OtError {
    /// The message, with every floating-point value spelled by `num`. The
    /// [`Display`](fmt::Display) impl passes Rust's spelling; the wasm
    /// bindings pass JavaScript's `String(x)` (`Infinity`, `NaN`, `1e-7`),
    /// so no float formatting is linked into the wasm. The wording is the
    /// same either way.
    pub fn message_with(&self, num: impl Fn(f64) -> String) -> String {
        match self {
            OtError::Allocation { phase, requested_bytes } => format!(
                "allocation failed (capacity in bytes): phase={phase}; requestedBytes={requested_bytes}; use fewer samples or the native build for WebAssembly's memory limit"
            ),
            OtError::Shape {
                expected,
                got,
                what,
            } => format!("{what}: expected length {expected}, got {got}"),
            OtError::Empty(what) => format!("{what} is empty"),
            OtError::InvalidWeights(what) => {
                format!("{what}: weights must be finite and non-negative")
            }
            OtError::InvalidCost => "cost matrix must be finite".to_string(),
            OtError::MassMismatch { sum_a, sum_b } => format!(
                "balanced OT needs equal mass: sum(a)={}, sum(b)={}",
                num(*sum_a),
                num(*sum_b)
            ),
            OtError::InvalidParameter(name, v) => {
                format!("invalid parameter {name}={}", num(*v))
            }
            OtError::IterationLimit => "iteration limit reached before optimality".to_string(),
            OtError::Infeasible => "problem is infeasible".to_string(),
            OtError::InvalidDiagram(what) => format!(
                "{what}: diagram points need birth <= death, no NaN, birth < +inf and death > -inf"
            ),
        }
    }
}

impl fmt::Display for OtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
          Self::Allocation{phase,requested_bytes}=>write!(f,"allocation failed (capacity in bytes): phase={phase}; requestedBytes={requested_bytes}; use fewer samples or the native build for WebAssembly's memory limit"),
          Self::Shape{expected,got,what}=>write!(f,"{what}: expected length {expected}, got {got}"),
          Self::Empty(what)=>write!(f,"{what} is empty"),
          Self::InvalidWeights(what)=>write!(f,"{what}: weights must be finite and non-negative"),
          Self::InvalidCost=>f.write_str("cost matrix must be finite"),
          Self::MassMismatch{sum_a,sum_b}=>write!(f,"balanced OT needs equal mass: sum(a)={sum_a}, sum(b)={sum_b}"),
          Self::InvalidParameter(name,v)=>write!(f,"invalid parameter {name}={v}"),
          Self::IterationLimit=>f.write_str("iteration limit reached before optimality"),
          Self::Infeasible=>f.write_str("problem is infeasible"),
          Self::InvalidDiagram(what)=>write!(f,"{what}: diagram points need birth <= death, no NaN, birth < +inf and death > -inf"),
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
            (OtError::Allocation {phase:"test", requested_bytes:32}, "allocation failed (capacity in bytes): phase=test; requestedBytes=32; use fewer samples or the native build for WebAssembly's memory limit"),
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
            assert_eq!(e.message_with(|v| v.to_string()), msg);
            let _: &dyn std::error::Error = &e;
        }
    }

    #[test]
    fn numbers_are_spelled_by_the_caller() {
        // the wording is fixed; only the spelling of numbers is the caller's
        let js = |v: f64| {
            if v.is_infinite() {
                if v > 0.0 { "Infinity" } else { "-Infinity" }.to_string()
            } else {
                format!("{v:e}")
            }
        };
        assert_eq!(
            OtError::InvalidParameter("tol", std::hint::black_box(f64::NEG_INFINITY))
                .message_with(js),
            "invalid parameter tol=-Infinity"
        );
        assert_eq!(
            OtError::InvalidParameter("tol", f64::INFINITY).message_with(js),
            "invalid parameter tol=Infinity"
        );
        assert_eq!(
            OtError::MassMismatch {
                sum_a: 1e-7,
                sum_b: 2e-7
            }
            .message_with(js),
            "balanced OT needs equal mass: sum(a)=1e-7, sum(b)=2e-7"
        );
        assert_eq!(
            OtError::InvalidParameter("tol", 1e-7).to_string(),
            "invalid parameter tol=0.0000001"
        );
    }
}
