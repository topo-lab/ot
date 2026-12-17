//! The LP-duality certificate of an exact OT result: a check of feasibility
//! and optimality that does not trust the solver ([`verify`]). It is the one
//! implementation behind `emdVerify` of `@topolab/ot` and the tests of
//! [`crate::emd`].
//!
//! **Rule.** Write `b'_j = b_j · Σa / Σb` (the targets the solver balanced
//! to), `r_i = Σ_j P_ij` and `c_j = Σ_i P_ij` (the plan's marginals),
//! `R_ij = M_ij − u_i − v_j` (reduced costs), `S = Σ_ij P_ij |M_ij|`,
//! `G = Σ_ij P_ij |R_ij|` (complementary slackness) and
//! `V = Σ_ij min(r_i, c_j) · max(0, −R_ij − tol · |M_ij|)` (dual
//! infeasibility beyond `tol` times each arc's own cost, weighted by the most
//! mass a plan with these marginals can put on the arc). The certificate
//! holds if and only if
//!
//! 1. the shapes match and every `P_ij`, `u_i`, `v_j` and the reported cost
//!    are finite;
//! 2. `|r_i − a_i| < tol · Σa` for every `i` and `|c_j − b'_j| < tol · Σa`
//!    for every `j` (relative to the total mass, and for `tol > 0` at least
//!    the smallest positive double, so that an exact plan passes when
//!    `tol · Σa` underflows; `tol = 0` never holds);
//! 3. `P_ij ≥ 0` for every `(i, j)`;
//! 4. `|⟨P, M⟩ − cost| ≤ tol · S`;
//! 5. `G + V ≤ tol · S`.
//!
//! Then every plan `Q ≥ 0` with the marginals of `P` has
//! `⟨P, M⟩ ≤ ⟨Q, M⟩ + tol · (S + ⟨Q, |M|⟩)`: the potentials cancel
//! (`Σ_ij (P_ij − Q_ij)(u_i + v_j) = 0`), so
//! `⟨P, M⟩ − ⟨Q, M⟩ = ⟨P, R⟩ − ⟨Q, R⟩ ≤ G + V + tol · ⟨Q, |M|⟩`, using
//! `Q_ij ≤ min(r_i, c_j)`. `R_ij` is evaluated with error-free sums
//! (TwoSum), within `2⁻⁵³ |R_ij| + 2⁻¹⁰⁴ (|M_ij| + |u_i| + |v_j|)` of its
//! exact value, so large potentials cannot round a violation away; `S`, `G`,
//! `V` and `⟨P, M⟩` are plain sums in row-major order. Potentials computed
//! in floating point carry rounding of order `2⁻⁵³ |u_i|`, `2⁻⁵³ |v_j|`,
//! which enters `G` and `V`: when the potentials are so much larger than the
//! costs that this exceeds `tol · S`, the result is rejected even if the
//! plan is optimal.
//!
//! **Problem and result.** The problem (`a`, `b`, `M`, `tol`) is checked as
//! [`crate::emd::emd`] checks it, and a bad one is a [`ProblemError`] (a
//! `RangeError` in JavaScript). A defect of the result's values (a
//! non-finite entry, a wrong length, a negative plan entry) is a
//! [`Violation`], never an error. The conditions are checked in the order
//! above and the first that fails is reported, in the words that
//! `test/fixtures/emd_verify.json` records.
//!
//! **What it certifies.** The certificate is a statement about the plan it
//! is given. [`crate::emd::emd`] returns a plan whose marginals are `a` and
//! `b'` up to integer rounding and balancing, which condition 2
//! accepts at the default `tol`; the returned cost is optimal for the plan's
//! own marginals, up to the bound above.

use crate::emd::{exponent, scale as units, scale2};
use crate::spell;
use crate::util::check_balanced;

/// What the certificate reads: a dense plan, its reported cost and the
/// potentials (an [`EmdResult`](crate::emd::EmdResult), or one built by
/// hand).
#[derive(Clone, Copy, Debug)]
pub struct Claim<'a> {
    /// The dense plan (`n × m`, row-major).
    pub plan: &'a [f64],
    /// The reported cost.
    pub cost: f64,
    /// Dual potential on the sources (length `n`).
    pub u: &'a [f64],
    /// Dual potential on the targets (length `m`).
    pub v: &'a [f64],
}

impl<'a> From<&'a crate::emd::EmdResult> for Claim<'a> {
    fn from(r: &'a crate::emd::EmdResult) -> Self {
        Claim {
            plan: &r.plan,
            cost: r.cost,
            u: &r.u,
            v: &r.v,
        }
    }
}

/// A problem the certificate cannot be checked against (checked in this
/// order).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ProblemError {
    /// `tol` is negative, `NaN` or infinite.
    Tolerance(f64),
    /// `a` or `b` (named) is not finite and non-negative with a positive
    /// finite total (an empty vector has total 0).
    Weights(&'static str),
    /// The totals differ by more than the relative `MASS_TOL` (1e-9).
    Mass {
        /// `Σa`.
        sum_a: f64,
        /// `Σb`.
        sum_b: f64,
    },
    /// `M` does not have `n · m` entries (`n · m` as a double, as
    /// JavaScript computes it).
    CostLength {
        /// `n · m`.
        expected: f64,
        /// `M`'s length.
        got: usize,
    },
    /// `M` holds a non-finite entry.
    CostNotFinite,
}

/// The first condition of the certificate that fails.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Violation {
    /// `plan`, `u` or `v` (named) has the wrong length.
    Length {
        /// Which array.
        what: &'static str,
        /// Its expected length.
        expected: usize,
        /// Its length.
        got: usize,
    },
    /// `plan`, `u` or `v` (named) holds a non-finite entry.
    NotFinite(&'static str),
    /// A sum needed to check the claim is outside the floating-point range.
    Arithmetic,
    /// The reported cost is not finite.
    CostNotFinite(f64),
    /// `|r_i − a_i| ≥ tol · Σa` (or `NaN`).
    RowMarginal {
        /// The row.
        i: usize,
        /// `r_i`.
        sum: f64,
        /// `a_i`.
        target: f64,
    },
    /// `|c_j − b'_j| ≥ tol · Σa` (or `NaN`).
    ColumnMarginal {
        /// The column.
        j: usize,
        /// `c_j`.
        sum: f64,
        /// `b'_j`.
        target: f64,
    },
    /// `P_ij < 0`, the first in row-major order.
    NegativeEntry {
        /// The row.
        i: usize,
        /// The column.
        j: usize,
    },
    /// `|⟨P, M⟩ − cost| > tol · S`.
    CostMismatch {
        /// The reported cost.
        reported: f64,
        /// `⟨P, M⟩`.
        primal: f64,
    },
    /// `G + V > tol · S` with `V > G`: named by the arc with the largest
    /// weighted violation.
    DualInfeasible {
        /// The arc's row.
        i: usize,
        /// The arc's column.
        j: usize,
        /// `R_ij` there.
        reduced: f64,
        /// `G`.
        slackness: f64,
        /// `V`.
        violations: f64,
        /// `tol · S`.
        bound: f64,
    },
    /// `G + V > tol · S` with `V ≤ G`.
    ComplementarySlacknessAndDualFeasibility {
        /// `G`.
        slackness: f64,
        /// `V`.
        violations: f64,
        /// `tol · S`.
        bound: f64,
    },
}

/// Why [`verify`] refused a result.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Rejection {
    /// The problem is invalid (an error, not a verdict).
    Problem(ProblemError),
    /// The certificate does not hold.
    Violation(Violation),
}

/// How numbers are spelled in messages: JavaScript's `String(x)` and
/// `x.toExponential()`.
pub trait Spelling {
    /// `String(x)`.
    fn number(&self, x: f64) -> String;
    /// `x.toExponential()`.
    fn exponential(&self, x: f64) -> String;
}

/// JavaScript's spelling, computed in Rust (`spell.rs`): what
/// [`Display`](core::fmt::Display) uses, so messages read the same natively
/// as in JavaScript.
#[derive(Clone, Copy, Debug, Default)]
pub struct JsSpelling;

impl Spelling for JsSpelling {
    fn number(&self, x: f64) -> String {
        spell::number(x)
    }
    fn exponential(&self, x: f64) -> String {
        spell::exponential(x)
    }
}

impl ProblemError {
    /// The message (`emdVerify`'s `RangeError`), numbers spelled by `sp`.
    pub fn message_with(&self, sp: &impl Spelling) -> String {
        match self {
            ProblemError::Tolerance(t) => {
                format!("tol must be finite and non-negative, got {}", sp.number(*t))
            }
            ProblemError::Weights(w) => {
                format!("{w}: weights must be finite and non-negative with a positive finite total")
            }
            ProblemError::Mass { sum_a, sum_b } => format!(
                "balanced OT needs equal mass: sum(a)={}, sum(b)={}",
                sp.number(*sum_a),
                sp.number(*sum_b)
            ),
            ProblemError::CostLength { expected, got } => format!(
                "M must have length a.length · b.length ({}), got length {got}",
                sp.number(*expected)
            ),
            ProblemError::CostNotFinite => "M: cost matrix must be finite".into(),
        }
    }
}

impl Violation {
    /// The reason (`emdVerify`'s `reason`), numbers spelled by `sp`.
    pub fn message_with(&self, sp: &impl Spelling) -> String {
        let sums = |g: f64, v: f64, b: f64| {
            format!(
                "slackness {} + violations {} > tol·S = {}",
                sp.exponential(g),
                sp.exponential(v),
                sp.exponential(b)
            )
        };
        match self {
            Violation::Length {
                what,
                expected,
                got,
            } => format!("{what}: expected length {expected}, got {got}"),
            Violation::NotFinite(what) => format!("{what} contains a non-finite entry"),
            Violation::Arithmetic => units::RANGE.to_string(),
            Violation::CostNotFinite(c) => {
                format!("reported cost {} is not finite", sp.number(*c))
            }
            Violation::RowMarginal { i, sum, target } => format!(
                "row marginal {i}: {} vs {}",
                sp.number(*sum),
                sp.number(*target)
            ),
            Violation::ColumnMarginal { j, sum, target } => format!(
                "column marginal {j}: {} vs {}",
                sp.number(*sum),
                sp.number(*target)
            ),
            Violation::NegativeEntry { i, j } => format!("negative plan entry at ({i},{j})"),
            Violation::CostMismatch { reported, primal } => format!(
                "reported cost {} differs from <P,M> = {}",
                sp.number(*reported),
                sp.number(*primal)
            ),
            Violation::DualInfeasible {
                i,
                j,
                reduced,
                slackness,
                violations,
                bound,
            } => format!(
                "dual infeasible at ({i},{j}): M − u − v = {}; {}",
                sp.exponential(*reduced),
                sums(*slackness, *violations, *bound)
            ),
            Violation::ComplementarySlacknessAndDualFeasibility {
                slackness,
                violations,
                bound,
            } => format!(
                "Combined complementary slackness and dual feasibility error exceeds tolerance: {}",
                sums(*slackness, *violations, *bound)
            ),
        }
    }
}

impl Rejection {
    /// The message, numbers spelled by `sp`.
    pub fn message_with(&self, sp: &impl Spelling) -> String {
        match self {
            Rejection::Problem(p) => p.message_with(sp),
            Rejection::Violation(v) => v.message_with(sp),
        }
    }
}

impl core::fmt::Display for Rejection {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.message_with(&JsSpelling))
    }
}

impl std::error::Error for Rejection {}

/// The total of valid weights (finite, non-negative, with a positive finite
/// total), else `None`.
fn weight_total(w: &[f64]) -> Option<f64> {
    let mut s = 0.0;
    for &x in w {
        if !(x >= 0.0) || !x.is_finite() {
            return None;
        }
        s += x;
    }
    (s > 0.0 && s.is_finite()).then_some(s)
}

/// Check the problem: `tol`, the weights, their balance, `M`'s length and
/// finiteness. Returns `Σa` and `Σa / Σb`.
fn check_problem(a: &[f64], b: &[f64], cost: &[f64], tol: f64) -> Result<(f64, f64), ProblemError> {
    if !(tol >= 0.0) || !tol.is_finite() {
        return Err(ProblemError::Tolerance(tol));
    }
    let sa = weight_total(a).ok_or(ProblemError::Weights("a"))?;
    let sb = weight_total(b).ok_or(ProblemError::Weights("b"))?;
    if check_balanced(sa, sb).is_err() {
        return Err(ProblemError::Mass {
            sum_a: sa,
            sum_b: sb,
        });
    }
    let expected = a.len() as f64 * b.len() as f64;
    if cost.len() as f64 != expected {
        return Err(ProblemError::CostLength {
            expected,
            got: cost.len(),
        });
    }
    if !cost.iter().all(|x| x.is_finite()) {
        return Err(ProblemError::CostNotFinite);
    }
    Ok((sa, sa / sb))
}

/// Check the LP-duality certificate of `claim` for the problem `a`, `b`,
/// `cost` (`M`) at `tol` (the module notes give the rule): `claim` is a
/// [`Claim`] or an [`EmdResult`](crate::emd::EmdResult). `Ok(())` when it
/// holds.
pub fn verify<'a>(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    claim: impl Into<Claim<'a>>,
    tol: f64,
) -> Result<(), Rejection> {
    let (mass, scale) = check_problem(a, b, cost, tol).map_err(Rejection::Problem)?;
    violation(a, b, cost, claim.into(), tol, mass, scale)
        .map_or(Ok(()), |v| Err(Rejection::Violation(v)))
}

/// The first violated condition, `None` when the certificate holds.
fn violation(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    r: Claim<'_>,
    tol: f64,
    mass: f64,
    scale: f64,
) -> Option<Violation> {
    let (n, m) = (a.len(), b.len());
    for (what, len, expected) in [
        ("plan", r.plan.len(), cost.len()),
        ("u", r.u.len(), n),
        ("v", r.v.len(), m),
    ] {
        if len != expected {
            return Some(Violation::Length {
                what,
                expected,
                got: len,
            });
        }
    }
    let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
    for (what, v) in [("plan", r.plan), ("potential u", r.u), ("potential v", r.v)] {
        if !finite(v) {
            return Some(Violation::NotFinite(what));
        }
    }
    if !r.cost.is_finite() {
        return Some(Violation::CostNotFinite(r.cost));
    }
    let mut rows = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
    let mut cols = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
    for i in 0..n {
        for j in 0..m {
            rows[i] += r.plan[i * m + j];
            cols[j] += r.plan[i * m + j];
        }
    }
    let marginal_tol = if tol > 0.0 {
        (tol * mass).max(f64::from_bits(1))
    } else {
        0.0
    };
    for i in 0..n {
        if !((rows[i] - a[i]).abs() < marginal_tol) {
            return Some(Violation::RowMarginal {
                i,
                sum: rows[i],
                target: a[i],
            });
        }
    }
    for j in 0..m {
        let target = b[j] * scale;
        if !((cols[j] - target).abs() < marginal_tol) {
            return Some(Violation::ColumnMarginal {
                j,
                sum: cols[j],
                target,
            });
        }
    }
    // Work in common cost and mass units. Include both potentials in
    // the range check, since claims can come from outside the solver.
    let values = cost.iter().chain(r.u).chain(r.v).copied();
    let max = values.clone().fold(0.0_f64, |a, x| a.max(x.abs()));
    // Large opposite potentials can cancel down to an ordinary cost.
    // Leave space below that cost for the tolerance and weighted errors.
    // Two factors below 2^451 leave over 120 bits for accumulation.
    let k = units::shift(max, values);
    let k = if k > 0 { k.min(exponent(max) - 450) } else { k };
    let mk = units::mass_shift(mass);
    let restore = |x| scale2(x, k + mk);
    let (mut primal, mut s, mut g, mut viol) = (0.0, 0.0, 0.0, 0.0);
    let (mut worst, mut at, mut at_rc) = (0.0, (0, 0), 0.0);
    for i in 0..n {
        for j in 0..m {
            let (p, c) = (r.plan[i * m + j], cost[i * m + j]);
            if !(p >= 0.0) {
                return Some(Violation::NegativeEntry { i, j });
            }
            let (p, c) = (scale2(p, -mk), scale2(c, -k));
            let rc = reduced_cost(c, scale2(r.u[i], -k), scale2(r.v[j], -k));
            primal += p * c;
            s += p * c.abs();
            g += p * rc.abs();
            // rows[i] and cols[j] are finite here (within tol · Σa of a
            // finite target), so f64::min and Math.min agree up to the sign of a
            // zero, which only `w > 0` reads
            let w = scale2(rows[i].min(cols[j]), -mk) * (-rc - tol * c.abs());
            if !rc.is_finite() || !w.is_finite() {
                return Some(Violation::Arithmetic);
            }
            if w > 0.0 {
                viol += w;
                if w > worst {
                    (worst, at, at_rc) = (w, (i, j), rc);
                }
            }
        }
    }
    let bound = tol * s;
    if ![primal, s, g + viol, bound].iter().all(|x| x.is_finite()) {
        return Some(Violation::Arithmetic);
    }
    let reported = scale2(r.cost, -k - mk);
    if (primal - reported).abs() > bound || (bound == 0.0 && reported == 0.0 && r.cost != 0.0) {
        return Some(Violation::CostMismatch {
            reported: r.cost,
            primal: restore(primal),
        });
    }
    if g + viol > bound {
        let (g, viol, bound) = (restore(g), restore(viol), restore(bound));
        return Some(if viol > g {
            Violation::DualInfeasible {
                i: at.0,
                j: at.1,
                reduced: scale2(at_rc, k),
                slackness: g,
                violations: viol,
                bound,
            }
        } else {
            Violation::ComplementarySlacknessAndDualFeasibility {
                slackness: g,
                violations: viol,
                bound,
            }
        });
    }
    None
}

/// `c − u − v` as `s₂ + (e₁ + e₂)` from two error-free sums (Knuth's TwoSum:
/// `s + e` is exactly `x + y`): within `2⁻⁵³ |R| + 2⁻¹⁰⁴ (|c| + |u| + |v|)`
/// of the exact value `R`, where the rounding of the plain expression grows
/// with `|u| + |v|`.
#[inline]
fn reduced_cost(c: f64, u: f64, v: f64) -> f64 {
    let (s1, e1) = two_sum(c, -u);
    let (s2, e2) = two_sum(s1, -v);
    s2 + (e1 + e2)
}

/// `x + y` as `(s, e)` with `s + e = x + y` exactly (Knuth's TwoSum).
#[inline]
fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let s = x + y;
    let t = s - x;
    (s, (x - (s - t)) + (y - t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emd::{emd, EmdOptions};

    fn check(a: &[f64], b: &[f64], c: &[f64], r: Claim<'_>, tol: f64) -> String {
        verify(a, b, c, r, tol).map_or_else(|e| e.to_string(), |()| String::new())
    }

    #[test]
    fn holds_for_an_optimal_result_and_names_each_defect() {
        let a = [0.4, 0.6];
        let b = [0.5, 0.5];
        let c = [1.0, 3.0, 2.0, 1.0];
        // the optimum by hand: P = [[0.4, 0], [0.1, 0.5]], u = (0, 1), v = (1, 0)
        let r = crate::emd::EmdResult {
            plan: vec![0.4, 0.0, 0.1, 0.5],
            cost: 0.4 + 0.2 + 0.5,
            u: vec![0.0, 1.0],
            v: vec![1.0, 0.0],
            pivots: 0,
        };
        assert_eq!(verify(&a, &b, &c, &r, 1e-12), Ok(()));
        let solved = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        assert_eq!(verify(&a, &b, &c, Claim::from(&solved), 1e-12), Ok(()));
        type Edit = dyn Fn(&mut Vec<f64>, &mut Vec<f64>, &mut Vec<f64>, &mut f64);
        let with = |f: &Edit| {
            let (mut p, mut u, mut v, mut cost) =
                (r.plan.clone(), r.u.clone(), r.v.clone(), r.cost);
            f(&mut p, &mut u, &mut v, &mut cost);
            check(
                &a,
                &b,
                &c,
                Claim {
                    plan: &p,
                    cost,
                    u: &u,
                    v: &v,
                },
                1e-12,
            )
        };
        assert_eq!(
            with(&|p, _, _, _| {
                p.pop();
            }),
            "plan: expected length 4, got 3"
        );
        assert_eq!(
            with(&|_, u, _, _| u.push(0.0)),
            "u: expected length 2, got 3"
        );
        assert_eq!(
            with(&|_, _, v, _| {
                v.pop();
            }),
            "v: expected length 2, got 1"
        );
        assert_eq!(
            with(&|p, _, _, _| p[1] = f64::NAN),
            "plan contains a non-finite entry"
        );
        assert_eq!(
            with(&|_, u, _, _| u[0] = f64::INFINITY),
            "potential u contains a non-finite entry"
        );
        assert_eq!(
            with(&|_, _, v, _| v[1] = f64::NAN),
            "potential v contains a non-finite entry"
        );
        assert_eq!(
            with(&|_, _, _, c| *c = f64::NEG_INFINITY),
            "reported cost -Infinity is not finite"
        );
        assert_eq!(
            with(&|p, _, _, _| p[0] += 0.1),
            "row marginal 0: 0.5 vs 0.4"
        );
        assert_eq!(
            with(&|p, _, _, _| {
                p[0] += 0.1;
                p[1] -= 0.1;
            }),
            "column marginal 0: 0.6 vs 0.5"
        );
        assert!(
            with(&|_, _, _, c| *c += 1.0).starts_with("reported cost 2.1 differs from <P,M> = 1.1")
        );
        assert!(with(&|_, u, _, _| u[0] += 10.0)
            .starts_with("dual infeasible at (0,0): M − u − v = -1e+1; "));
        assert!(with(&|_, u, _, _| u.fill(-100.0)).starts_with("Combined complementary slackness and dual feasibility error exceeds tolerance: slackness "));
        assert_eq!(
            with(&|p, _, _, _| {
                // a 2 × 2 cycle keeps the marginals
                p[1] -= 0.25;
                p[0] += 0.25;
                p[2] -= 0.25;
                p[3] += 0.25;
            }),
            "negative plan entry at (0,1)"
        );
    }

    #[test]
    fn a_bad_problem_is_an_error_before_any_violation() {
        let nan = [f64::NAN];
        let all_nan = Claim {
            plan: &nan,
            cost: f64::NAN,
            u: &nan,
            v: &nan,
        };
        let problem =
            |a: &[f64], b: &[f64], c: &[f64], tol| verify(a, b, c, all_nan, tol).unwrap_err();
        use ProblemError::*;
        let p = Rejection::Problem;
        assert_eq!(problem(&[1.0], &[1.0], &[0.0], -1.0), p(Tolerance(-1.0)));
        assert!(
            matches!(problem(&[1.0], &[1.0], &[0.0], f64::NAN), Rejection::Problem(Tolerance(t)) if t.is_nan())
        );
        assert_eq!(
            problem(&[1.0], &[1.0], &[0.0], f64::INFINITY),
            p(Tolerance(f64::INFINITY))
        );
        assert_eq!(problem(&[], &[1.0], &[], 1e-9), p(Weights("a")));
        assert_eq!(
            problem(&[1e308, 1e308], &[1.0], &[0.0; 2], 1e-9),
            p(Weights("a"))
        );
        assert_eq!(
            problem(&[1.0], &[-1.0, 2.0], &[0.0; 2], 1e-9),
            p(Weights("b"))
        );
        assert_eq!(
            problem(&[1.0], &[2.0], &[0.0], 1e-9),
            p(Mass {
                sum_a: 1.0,
                sum_b: 2.0
            })
        );
        assert_eq!(
            problem(&[1.0], &[1.0], &[0.0; 2], 1e-9),
            p(CostLength {
                expected: 1.0,
                got: 2
            })
        );
        assert_eq!(
            problem(&[1.0], &[1.0], &[f64::INFINITY], 1e-9),
            p(CostNotFinite)
        );
        // the problem passes: now the result is judged
        assert_eq!(
            verify(&[1.0], &[1.0], &[0.0], all_nan, 1e-9),
            Err(Rejection::Violation(Violation::NotFinite("plan")))
        );
        let messages = [
            (
                ProblemError::Tolerance(f64::NAN),
                "tol must be finite and non-negative, got NaN",
            ),
            (
                ProblemError::Weights("b"),
                "b: weights must be finite and non-negative with a positive finite total",
            ),
            (
                ProblemError::Mass {
                    sum_a: 1.0,
                    sum_b: 2e-7,
                },
                "balanced OT needs equal mass: sum(a)=1, sum(b)=2e-7",
            ),
            (
                ProblemError::CostLength {
                    expected: 25.0,
                    got: 24,
                },
                "M must have length a.length · b.length (25), got length 24",
            ),
            (ProblemError::CostNotFinite, "M: cost matrix must be finite"),
        ];
        for (p, text) in messages {
            assert_eq!(Rejection::Problem(p).to_string(), text);
        }
        let _: &dyn std::error::Error = &Rejection::Problem(ProblemError::CostNotFinite);
    }

    #[test]
    fn emd_results_hold_at_the_default_tol_at_every_mass_scale() {
        // the marginal conditions are relative to Σa: emd's rounding of the
        // masses (within 2⁻⁵² Σa) passes at tol = 1e-9 whatever the scale
        let mut seed = 1u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f64::from(seed) / 4294967296.0
        };
        for k in -6..=12 {
            let total = 10f64.powi(k);
            for t in 0..60 {
                let (n, m) = (2 + t % 9, 2 + (t / 4) % 9);
                let mut a: Vec<f64> = (0..n).map(|_| rnd()).collect();
                let mut b: Vec<f64> = (0..m).map(|_| rnd()).collect();
                let (sa, sb) = (a.iter().sum::<f64>(), b.iter().sum::<f64>());
                a.iter_mut().for_each(|x| *x = *x / sa * total);
                b.iter_mut().for_each(|x| *x = *x / sb * total);
                let c: Vec<f64> = (0..n * m).map(|_| rnd()).collect();
                let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
                assert_eq!(
                    check(&a, &b, &c, Claim::from(&r), 1e-9),
                    "",
                    "total {total:e}, {n} × {m}"
                );
            }
        }
        // a marginal off by more than tol · Σa is still a violation
        let (a, b, c) = ([1e12, 1e12], [1e12, 1e12], [0.0, 1.0, 1.0, 0.0]);
        let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        let mut plan = r.plan.clone();
        plan[0] += 2e3 * 1.0000001;
        let claim = Claim {
            plan: &plan,
            cost: r.cost,
            u: &r.u,
            v: &r.v,
        };
        assert!(check(&a, &b, &c, claim, 1e-9).starts_with("row marginal 0: "));
        // the same row total, column 0 off by 3e3 > tol · Σa = 2e3
        plan[0] = r.plan[0] + 3e3;
        plan[1] = r.plan[1] - 3e3;
        let claim = Claim {
            plan: &plan,
            cost: r.cost,
            u: &r.u,
            v: &r.v,
        };
        assert!(check(&a, &b, &c, claim, 1e-9).starts_with("column marginal 0: "));
    }

    #[test]
    fn an_exact_plan_passes_when_tol_times_the_mass_underflows() {
        // 1e-30 · 1e-300 underflows to 0, and |r_i − a_i| < 0 never holds
        let (a, c) = ([1e-300, 1e-300], [0.0, 1.0, 1.0, 0.0]);
        let r = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
        assert_eq!(check(&a, &a, &c, Claim::from(&r), 1e-30), "");
        // a marginal that is off is still a violation
        let mut plan = r.plan.clone();
        plan[0] *= 2.0;
        let claim = Claim {
            plan: &plan,
            cost: r.cost,
            u: &r.u,
            v: &r.v,
        };
        assert!(check(&a, &a, &c, claim, 1e-30).starts_with("row marginal 0: "));
        assert_eq!(
            check(&a, &a, &c, Claim::from(&r), 0.0),
            "row marginal 0: 1e-300 vs 1e-300"
        );
    }

    #[test]
    fn tol_zero_never_holds() {
        let r = emd(&[1.0], &[1.0], &[2.0], &EmdOptions::default()).unwrap();
        assert_eq!(
            check(&[1.0], &[1.0], &[2.0], Claim::from(&r), 0.0),
            "row marginal 0: 1 vs 1"
        );
        assert_eq!(check(&[1.0], &[1.0], &[2.0], Claim::from(&r), 1e-300), "");
    }
}

#[cfg(test)]
mod range_tests {
    use super::*;

    #[test]
    fn scaling_cannot_round_a_false_cost_to_zero() {
        let a = [0.5, 0.5];
        let c = [0.0, 1e308, 1e308, 0.0];
        let r = Claim {
            plan: &[0.5, 0.0, 0.0, 0.5],
            cost: f64::from_bits(1),
            u: &[0.0; 2],
            v: &[0.0; 2],
        };
        assert_eq!(
            verify(&a, &a, &c, r, 1e-9),
            Err(Rejection::Violation(Violation::CostMismatch {
                reported: r.cost,
                primal: 0.0
            }))
        );
    }

    #[test]
    fn nonfinite_certificate_arithmetic_cannot_pass() {
        let a = [1.0, 1.0];
        let c = [f64::MAX, f64::from_bits(1), 0.0, f64::MAX];
        let claim = Claim {
            plan: &[1.0, 0.0, 0.0, 1.0],
            cost: 0.0,
            u: &[0.0; 2],
            v: &[0.0; 2],
        };
        for u in [&[0.0; 2], &[-f64::MAX; 2], &[f64::MAX / 2.0; 2]] {
            let err = verify(&a, &a, &c, Claim { u, ..claim }, 1e-9).unwrap_err();
            assert_eq!(err, Rejection::Violation(Violation::Arithmetic));
            assert_eq!(err.to_string(), units::RANGE.to_string());
        }
    }
}
