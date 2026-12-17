//! Error type shared by all solvers.

use core::fmt;

/// Errors returned by ot-core solvers. Solvers never panic on bad input.
/// New variants may be added in a minor release: match with a wildcard arm.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum OtError {
    /// A slice had the wrong length.
    Shape {
        /// Expected length (a product of sizes, computed in `u64`, so it is
        /// the true length even where `usize` has 32 bits).
        expected: u64,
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
    /// A parameter is out of range.
    InvalidParameter {
        /// The parameter.
        name: &'static str,
        /// Its value.
        value: f64,
        /// The values it may take, as the message says them after "must
        /// be" ("finite and ≥ 1").
        valid: &'static str,
    },
    /// An entry of a vector or matrix argument is out of range.
    InvalidEntry {
        /// The argument.
        what: &'static str,
        /// The entry's index in the flat (row-major) slice.
        index: u64,
        /// Its value.
        value: f64,
        /// The values it may take, as the message says them after "must
        /// be" ("finite").
        valid: &'static str,
    },
    /// The input needs more of something than a fixed limit allows; refused
    /// before anything that size is allocated.
    TooLarge {
        /// Who refuses it, as the message names it ("diagramWasserstein").
        what: &'static str,
        /// How many the input needs, in `u64` (the true count where `usize`
        /// has 32 bits).
        needed: u64,
        /// What is counted ("cost entries").
        unit: &'static str,
        /// The most accepted.
        limit: u64,
        /// After the limit: what it means for the input and what to do
        /// instead.
        hint: &'static str,
    },
    /// The exact solver hit its pivot limit before optimality.
    IterationLimit,
    /// A persistence diagram has an odd length or a point that is not
    /// `birth ≤ death` (NaN, `death < birth`, `birth = +∞` or `death = −∞`).
    InvalidDiagram(&'static str),
    /// A result that a double cannot represent; the message says which and
    /// what to do instead.
    Unrepresentable(&'static str),
}

impl OtError {
    /// The message, with every floating-point value spelled by `num`. The
    /// [`Display`](fmt::Display) impl passes Rust's spelling; the wasm
    /// bindings pass JavaScript's `String(x)` (`Infinity`, `NaN`, `1e-7`),
    /// so no float formatting is linked into the wasm. The wording is the
    /// same either way.
    pub fn message_with(&self, num: impl Fn(f64) -> String) -> String {
        match self {
            OtError::Shape {
                expected,
                got,
                what,
            } => format!(
                "{what}: expected length {}, got {got}",
                // through `num`: no u64 formatting is linked into the wasm
                num(*expected as f64)
            ),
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
            OtError::InvalidParameter { name: name @ ("the marginal error of initial_plan" | "the marginal error of initialPlan"), value, valid } => {
                let argument = name.trim_start_matches("the marginal error of ");
                format!("The marginal error of {argument} exceeds the allowed tolerance. Expected {valid}, got {}", num(*value))
            }
            OtError::InvalidParameter { name, value, valid } => {
                format!("{name} must be {valid}, got {}", num(*value))
            }
            OtError::InvalidEntry {
                what,
                index,
                value,
                valid,
            } => format!(
                "{what}[{}] must be {valid}, got {}",
                num(*index as f64),
                num(*value)
            ),
            OtError::TooLarge { what: "persistence::wasserstein", needed, limit, .. } => format!(
                "persistence::wasserstein exceeds the cost-entry limit. Use fewer points or persistence::bottleneck. Required {} cost entries, limit {}.",
                num(*needed as f64),num(*limit as f64)
            ),
            OtError::TooLarge {
                what,
                needed,
                unit,
                limit,
                hint,
            } => format!(
                "{what} needs {} {unit}, above the limit of {} {hint}",
                num(*needed as f64),
                num(*limit as f64)
            ),
            OtError::IterationLimit => "iteration limit reached before optimality".to_string(),
            OtError::InvalidDiagram(what) => format!(
                "{what}: diagram points need birth <= death, no NaN, birth < +inf and death > -inf"
            ),
            OtError::Unrepresentable(message) => (*message).to_string(),
        }
    }
}

impl fmt::Display for OtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message_with(|v| v.to_string()))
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
                OtError::InvalidParameter {
                    name: "reg",
                    value: 0.0,
                    valid: "positive and finite",
                },
                "reg must be positive and finite, got 0",
            ),
            (
                OtError::InvalidParameter {
                    name: "the marginal error of initial_plan",
                    value: 0.25,
                    valid: "at most 1e-10",
                },
                "The marginal error of initial_plan exceeds the allowed tolerance. Expected at most 1e-10, got 0.25",
            ),
            (
                OtError::TooLarge {
                    what: "persistence::wasserstein",
                    needed: 16_777_217,
                    unit: "cost entries",
                    limit: 1 << 24,
                    hint: "Use fewer points or persistence::bottleneck.",
                },
                "persistence::wasserstein exceeds the cost-entry limit. Use fewer points or persistence::bottleneck. Required 16777217 cost entries, limit 16777216.",
            ),
            (
                OtError::InvalidEntry {
                    what: "C1",
                    index: 3,
                    value: f64::NAN,
                    valid: "finite",
                },
                "C1[3] must be finite, got NaN",
            ),
            (
                OtError::TooLarge {
                    what: "diagramWasserstein",
                    needed: 4_295_098_369,
                    unit: "cost entries",
                    limit: 1 << 24,
                    hint: "(about 4096 points per side); use fewer points or diagramBottleneck",
                },
                "diagramWasserstein needs 4295098369 cost entries, above the limit of 16777216 \
                 (about 4096 points per side); use fewer points or diagramBottleneck",
            ),
            (
                OtError::IterationLimit,
                "iteration limit reached before optimality",
            ),
            (
                OtError::InvalidDiagram("dgm1"),
                "dgm1: diagram points need birth <= death, no NaN, birth < +inf and death > -inf",
            ),
            (
                OtError::Unrepresentable("the distance overflows"),
                "the distance overflows",
            ),
            (
                OtError::Shape {
                    expected: 1 << 32,
                    got: 0,
                    what: "cost",
                },
                "cost: expected length 4294967296, got 0",
            ),
        ];
        for (e, msg) in cases {
            assert_eq!(e.to_string(), msg);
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
        let tol = |value| OtError::InvalidParameter {
            name: "tol",
            value,
            valid: "finite and non-negative",
        };
        assert_eq!(
            tol(f64::INFINITY).message_with(js),
            "tol must be finite and non-negative, got Infinity"
        );
        assert_eq!(
            tol(f64::NEG_INFINITY).message_with(js),
            "tol must be finite and non-negative, got -Infinity"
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
            tol(1e-7).to_string(),
            "tol must be finite and non-negative, got 0.0000001"
        );
    }
}
