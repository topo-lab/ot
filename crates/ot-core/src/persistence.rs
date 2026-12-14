//! Distances between persistence diagrams: exact Wasserstein `W_q` and the
//! exact bottleneck distance.
//!
//! A diagram is a flat slice `[b₀, d₀, b₁, d₁, …]` of (birth, death) points
//! with `b ≤ d`. Points with `d = +∞`, `b = −∞` or both are *essential*; they
//! are matched only among their own kind, finite points never to them.
//!
//! **Wasserstein** (Mileyko, Mukherjee, Harer 2011, *Probability measures on
//! the space of persistence diagrams*, Inverse Problems 27; Edelsbrunner &
//! Harer 2010, *Computational Topology*, VIII.2): with ground metric `L_p`,
//!
//! ```text
//! W_q(X, Y)^q = min over partial matchings σ of
//!               Σ_{matched} ‖x − σ(x)‖_p^q + Σ_{unmatched u} ‖u − π(u)‖_p^q,
//! ```
//!
//! where `π(u)` is the closest diagonal point, `‖(b,d) − π(b,d)‖_p =
//! (d − b) 2^{1/p − 1}`. The finite part is the transportation problem with the
//! diagonal as one extra node on each side (the formulation GUDHI solves with
//! POT): `n` points of `X` plus a diagonal node of supply `m`, against `m`
//! points of `Y` plus a diagonal node of demand `n`, diagonal–diagonal cost 0.
//! It is solved exactly by the network simplex of [`crate::emd`], started
//! from the basis that sends every point to the diagonal and never pricing
//! a pair whose cost is at least its two diagonal costs (some optimum avoids
//! all of them); every pivot is certified from the cycle's own costs, so
//! neither the scale of the diagram nor far points or clusters hide an
//! improvement (`W_q(X, X) = 0`, `W_q(kX, kY) = k W_q(X, Y)`). Its supplies
//! are integers, so the optimal vertex is a matching. A term that overflows
//! to `+∞` (a diagonal
//! cost or an essential gap to the power `q`) is refused. Essential points are
//! matched in sorted order of their finite coordinate, which is optimal for
//! `|·|^q`, `q ≥ 1` (Villani 2003, Thm 2.18); if the counts of a kind differ
//! the distance is `+∞`. This is GUDHI's and Hera's convention.
//!
//! **Bottleneck** (`L_∞` ground metric): the smallest `r` such that the
//! diagrams have a matching with every edge `≤ r`, unmatched points within
//! `r` of the diagonal. Following Efrat, Itai, Katz 2001 (*Geometry helps in
//! bottleneck matching and related problems*, Algorithmica 31) and Kerber,
//! Morozov, Nigmetov 2017 (*Geometry helps to compare persistence diagrams*,
//! ACM JEA 22, arXiv:1606.03357, §3): the answer is one of the candidate
//! values (a point–point `L_∞` distance or a point's diagonal distance), and
//! for a threshold `r` feasibility is a bipartite matching question decided
//! with augmenting paths whose neighbour queries go to a k-d tree that
//! deletes points as the search visits them, so no graph is ever built.
//! Two departures from that paper, both for speed: (1) with the diagonal
//! handled as above, a feasible matching exists iff the far points of `X`
//! (diagonal distance `> r`) can all be matched into `Y` and the far points
//! of `Y` into `X` (Mendelsohn & Dulmage 1958), so feasibility is two
//! one-sided matching problems over the points only, and the optimal matching
//! is assembled from the two at the end; (2) the search starts from the lower
//! bound `max_u min(diag(u), nearest other-diagram point)`, often the answer,
//! bisects on values while the interval is wide, then binary-searches the
//! candidate values left in it, warm-starting each test from the last
//! feasible matchings.

use crate::emd::{diagonal_matching, EmdOptions};
use crate::util::sort_pairs;
use crate::OtError;

// 128 MiB for the dense f64 cost matrix; the simplex needs additional
// workspace. Reject before allocation so a request cannot trap WASM.
const MAX_WASSERSTEIN_COST_ENTRIES: u64 = 1 << 24;

/// `rows · cols` in `u64` (a 32-bit `usize` would cap it), refused above the
/// limit with the true count ([`OtError::TooLarge`]).
fn dense_cost_entries(rows: usize, cols: usize) -> Result<usize, OtError> {
    let count = crate::util::matrix_len(rows, cols);
    if count > MAX_WASSERSTEIN_COST_ENTRIES {
        return Err(too_many_cost_entries(count));
    }
    Ok(count as usize)
}

/// The refusal of a dense problem of `count` cost entries.
fn too_many_cost_entries(count: u64) -> OtError {
    OtError::TooLarge {
        what: "diagramWasserstein",
        needed: count,
        unit: "cost entries",
        limit: MAX_WASSERSTEIN_COST_ENTRIES,
        hint: "(about 4096 finite points per side); use fewer points or diagramBottleneck",
    }
}

#[cfg(test)]
mod memory_budget_tests {
    use super::*;

    #[test]
    fn a_pivot_limit_is_an_error_even_during_the_underflow_check() {
        // Two identical points need a pivot to connect the trees and
        // another to move mass. Squaring the tiny costs first rounds
        // them to zero, so only the order-one check needs those pivots.
        let opts = EmdOptions { max_pivots: 1 };
        let d = [0., 1e-200];
        for order in [1., 2.] {
            assert_eq!(
                wasserstein_with_options(&d, &d, order, f64::INFINITY, &opts),
                Err(OtError::IterationLimit)
            );
            assert_eq!(
                wasserstein(&d, &d, order, f64::INFINITY).unwrap().distance,
                0.
            );
        }
    }

    #[test]
    fn a_small_pivot_budget_preserves_input_and_range_errors() {
        let opts = EmdOptions { max_pivots: 1 };
        let inf = f64::INFINITY;
        let solve = |x: &[f64], y: &[f64], q, p| wasserstein_with_options(x, y, q, p, &opts);
        let d = [0., 2.];
        let bad = [2., 0.];
        assert_eq!(
            solve(&bad, &d, 1., inf),
            Err(OtError::InvalidDiagram("dgm1"))
        );
        assert_eq!(
            solve(&d, &bad, 1., inf),
            Err(OtError::InvalidDiagram("dgm2"))
        );
        assert_eq!(
            solve(&d, &d, 0., inf),
            Err(OtError::InvalidParameter {
                name: "order",
                value: 0.,
                valid: "finite and ≥ 1"
            })
        );
        assert_eq!(
            solve(&d, &d, 1., 0.),
            Err(OtError::InvalidParameter {
                name: "internal_p",
                value: 0.,
                valid: "≥ 1 or Infinity"
            })
        );
        // Incompatible essential parts and one-sided diagrams need no pivots.
        assert_eq!(solve(&[0., inf], &d, 1., inf).unwrap().distance, inf);
        assert_eq!(solve(&d, &[], 1., inf).unwrap().matching, [(Some(0), None)]);
        assert_eq!(solve(&[], &d, 1., inf).unwrap().matching, [(None, Some(0))]);
        assert_eq!(solve(&[0., 1e200], &d, 2., inf), Err(power_overflow(2.)));
        let huge = [-1e308, 1e308, -1e308, 1e308];
        assert_eq!(solve(&huge, &[], 1., inf), Err(power_overflow(1.)));
        assert_eq!(
            solve(&[0., 1e-200], &[], 2., inf),
            Err(OtError::Unrepresentable(
                "the distances to the power order underflow: scale the diagrams up or lower order"
            ))
        );
    }

    #[test]
    fn dense_budget_checks_boundary_and_integer_overflow_before_allocation() {
        assert_eq!(dense_cost_entries(4096, 4096).unwrap(), 1 << 24);
        assert!(dense_cost_entries(4097, 4097).is_err());
        assert!(dense_cost_entries(usize::MAX, 2).is_err());
        // the true count, not one capped at usize::MAX of wasm32
        assert_eq!(
            dense_cost_entries(65536, 65536),
            Err(too_many_cost_entries(4294967296))
        );
        assert_eq!(
            too_many_cost_entries(4295098369).to_string(),
            "diagramWasserstein needs 4295098369 cost entries, above the limit of 16777216 \
             (about 4096 finite points per side); use fewer points or diagramBottleneck"
        );
        let d: Vec<f64> = (0..12000)
            .flat_map(|i| [i as f64, i as f64 + 1.0])
            .collect();
        assert_eq!(
            wasserstein(&d, &d, 2.0, f64::INFINITY),
            Err(too_many_cost_entries(12001 * 12001))
        );
    }
}

/// A matched pair `(i, j)` of point indices into the two diagrams; `None` is
/// the diagonal.
pub type Pair = (Option<usize>, Option<usize>);

/// A distance between two diagrams and a matching that attains it.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagramMatching {
    /// `W_q` (or the bottleneck distance); `+∞` when the essential parts
    /// cannot be matched (different numbers of essential points of a kind).
    pub distance: f64,
    /// Pairs `(i, j)` of point indices into the two input diagrams; `None`
    /// stands for the diagonal. Every point appears exactly once. Empty when
    /// `distance` is `+∞`.
    pub matching: Vec<Pair>,
}

/// A diagram split by kind; indices refer to the input points.
struct Split {
    pts: Vec<[f64; 2]>,
    idx: Vec<usize>,
    /// `(b, +∞)`: birth and index.
    births: Vec<(f64, usize)>,
    /// `(−∞, d)`: death and index.
    deaths: Vec<(f64, usize)>,
    /// `(−∞, +∞)`.
    both: Vec<usize>,
}

fn split(d: &[f64], what: &'static str) -> Result<Split, OtError> {
    if d.len() % 2 != 0 {
        return Err(OtError::Shape {
            expected: (d.len() - 1) as u64,
            got: d.len(),
            what,
        });
    }
    let mut s = Split {
        pts: memory_phase::capacity_vec!(d.len() / 2, (d.len()) as u64 / 2u64),
        idx: memory_phase::capacity_vec!(d.len() / 2, (d.len()) as u64 / 2u64),
        births: Vec::new(),
        deaths: Vec::new(),
        both: Vec::new(),
    };
    for (k, p) in d.chunks_exact(2).enumerate() {
        let (b, e) = (p[0], p[1]);
        // NaN fails `b <= e`; `b = +∞` or `e = −∞` would need `b = e = ±∞`.
        if !(b <= e) || b == f64::INFINITY || e == f64::NEG_INFINITY {
            return Err(OtError::InvalidDiagram(what));
        }
        match (b.is_finite(), e.is_finite()) {
            (true, true) => {
                s.pts.push([b, e]);
                s.idx.push(k);
            }
            (true, false) => s.births.push((b, k)),
            (false, true) => s.deaths.push((e, k)),
            (false, false) => s.both.push(k),
        }
    }
    Ok(s)
}

/// Matches the essential parts kind by kind in sorted order; returns the
/// per-pair `|Δ|` values and the pairs, or `None` if a count differs.
fn essential(x: &Split, y: &Split) -> Option<(Vec<f64>, Vec<Pair>)> {
    if x.births.len() != y.births.len()
        || x.deaths.len() != y.deaths.len()
        || x.both.len() != y.both.len()
    {
        return None;
    }
    let mut gaps = Vec::new();
    let mut pairs = Vec::new();
    for (u, v) in [(&x.births, &y.births), (&x.deaths, &y.deaths)] {
        let (mut u, mut v) = (u.clone(), v.clone());
        sort_pairs(&mut u);
        sort_pairs(&mut v);
        for (p, q) in u.iter().zip(&v) {
            gaps.push((p.0 - q.0).abs());
            pairs.push((Some(p.1), Some(q.1)));
        }
    }
    for (&i, &j) in x.both.iter().zip(&y.both) {
        pairs.push((Some(i), Some(j)));
    }
    Some((gaps, pairs))
}

/// `L_p` distance between two finite points (`p = ∞` allowed).
#[inline]
fn ground(u: [f64; 2], v: [f64; 2], p: f64) -> f64 {
    lp_norm((u[0] - v[0]).abs(), (u[1] - v[1]).abs(), p)
}

/// `‖(a, b)‖_p` for `a, b ≥ 0`. For `p = 2` and finite `p ≠ 1` the sum of
/// powers is used when it is finite and normal (the bits of every ordinary
/// distance); when a power overflows (a gap above about `1.3e154` for
/// `p = 2`) or underflows, the norm is `h · ‖(a/h, b/h)‖_p` with
/// `h = max(a, b)`, whose terms are at most 1, so it is accurate wherever
/// it is representable.
fn lp_norm(a: f64, b: f64, p: f64) -> f64 {
    if p == f64::INFINITY {
        return a.max(b);
    }
    if p == 1.0 {
        return a + b;
    }
    let s = if p == 2.0 {
        a * a + b * b
    } else {
        musl_math::pow(a, p) + musl_math::pow(b, p)
    };
    if s.is_finite() && s >= f64::MIN_POSITIVE {
        return if p == 2.0 {
            s.sqrt()
        } else {
            musl_math::pow(s, 1.0 / p)
        };
    }
    let h = a.max(b);
    if h == 0.0 || h == f64::INFINITY {
        h
    } else {
        // a/h or b/h is 1, so the sum is in [1, 2]: one level of recursion
        h * lp_norm(a / h, b / h, p)
    }
}

/// The `L_p` distance of a finite point to the diagonal, `(d − b) · df` with
/// `df = diag_factor(p)`, to the power `q`. When `d − b` overflows, each
/// coordinate is scaled first; the two forms agree whenever the first is
/// finite. One call per point, not inlined at each use.
#[inline(never)]
fn diag_cost(u: [f64; 2], df: f64, q: f64) -> f64 {
    let g = u[1] - u[0];
    pow_q(
        if g.is_finite() {
            g * df
        } else {
            u[1] * df - u[0] * df
        },
        q,
    )
}

/// `L_p` distance to the diagonal is `(d − b) · diag_factor(p)`.
fn diag_factor(p: f64) -> f64 {
    if p == f64::INFINITY {
        0.5
    } else {
        musl_math::pow(2.0, 1.0 / p - 1.0)
    }
}

/// `x^q` with exact squaring for `q = 2`.
#[inline]
fn pow_q(x: f64, q: f64) -> f64 {
    if q == 1.0 {
        x
    } else if q == 2.0 {
        x * x
    } else {
        musl_math::pow(x, q)
    }
}

/// Exact `W_q` between two diagrams with ground metric `L_p`.
///
/// `order` (`q`) must be finite and `≥ 1`; `internal_p` must be `≥ 1` or
/// `+∞`. Returns the distance and an optimal matching. Distances between
/// points and to the diagonal are computed without overflow wherever they
/// are representable. The distance is returned only when the powers it is
/// summed from are representable: [`OtError::Unrepresentable`] when a
/// point's distance to the diagonal (or a gap between matched essential
/// points) to the power `q`, or the sum of the matched powers, overflows,
/// and when the sum is below [`POWER_SUM_FLOOR`] although the diagrams
/// differ, where powers that underflowed could have changed the distance.
/// The message says so and what to do: `W_q(kX, kY) = k · W_q(X, Y)`, so
/// scaling the diagrams, or a lower `order`, brings the powers into range.
/// The dense problem of `n` and `m` finite points has `(n + 1)(m + 1)` cost
/// entries; above 2²⁴ of them it is [`OtError::TooLarge`], before any is
/// allocated.
pub fn wasserstein(
    dgm1: &[f64],
    dgm2: &[f64],
    order: f64,
    internal_p: f64,
) -> Result<DiagramMatching, OtError> {
    wasserstein_with_options(dgm1, dgm2, order, internal_p, &EmdOptions::default())
}

// The pivot budget applies separately to each simplex solve, including
// the order-one check when the sum of powers is too small to trust.
fn wasserstein_with_options(
    dgm1: &[f64],
    dgm2: &[f64],
    order: f64,
    internal_p: f64,
    opts: &EmdOptions,
) -> Result<DiagramMatching, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(9);
    let x = split(dgm1, "dgm1")?;
    let y = split(dgm2, "dgm2")?;
    if !(order >= 1.0) || !order.is_finite() {
        return Err(OtError::InvalidParameter {
            name: "order",
            value: order,
            valid: "finite and ≥ 1",
        });
    }
    if !(internal_p >= 1.0) {
        return Err(OtError::InvalidParameter {
            name: "internal_p",
            value: internal_p,
            valid: "≥ 1 or Infinity",
        });
    }
    let Some((gaps, mut matching)) = essential(&x, &y) else {
        return Ok(DiagramMatching {
            distance: f64::INFINITY,
            matching: Vec::new(),
        });
    };
    let mut total: f64 = gaps.iter().map(|&g| pow_q(g, order)).sum();
    let (n, m) = (x.pts.len(), y.pts.len());
    let df = diag_factor(internal_p);
    let to_diag = |u: [f64; 2]| diag_cost(u, df, order);
    // A term that overflows to +∞ (a point's diagonal cost, or a gap between
    // essential points, to the power q) would make the transport tolerance
    // infinite and stop the simplex at its starting basis, or return +∞ for a
    // finite distance: refused. Pair costs may overflow: such pairs are never
    // priced (rerouting through the diagonal is cheaper).
    if !total.is_finite() || x.pts.iter().chain(&y.pts).any(|&u| !to_diag(u).is_finite()) {
        return Err(power_overflow(order));
    }
    if n == 0 || m == 0 {
        for (k, &u) in x.pts.iter().enumerate() {
            total += to_diag(u);
            matching.push((Some(x.idx[k]), None));
        }
        for (k, &v) in y.pts.iter().enumerate() {
            total += to_diag(v);
            matching.push((None, Some(y.idx[k])));
        }
    } else {
        // (n+1)×(m+1): points of X and a diagonal node of supply m against
        // points of Y and a diagonal node of demand n.
        let (rows, cols) = (n + 1, m + 1);
        let entries = dense_cost_entries(rows, cols)?;
        let mut c = memory_phase::capacity_repeat!(0.0, entries, (entries) as u64);
        for (i, &u) in x.pts.iter().enumerate() {
            let row = &mut c[i * cols..(i + 1) * cols];
            for (cj, &v) in row.iter_mut().zip(&y.pts) {
                *cj = pow_q(ground(u, v, internal_p), order);
            }
            row[m] = to_diag(u);
        }
        for (j, &v) in y.pts.iter().enumerate() {
            c[n * cols + j] = to_diag(v);
        }
        // Integer supplies: every flow the simplex produces is an integer.
        let r = diagonal_matching(n, m, &c, opts)?;
        total += r.cost;
        for (&e, &p) in r.support.iter().zip(&r.mass) {
            let (i, j) = (e / cols, e % cols);
            if p > 0.5 && (i < n || j < m) {
                matching.push(((i < n).then(|| x.idx[i]), (j < m).then(|| y.idx[j])));
            }
        }
    }
    if !total.is_finite() {
        return Err(power_overflow(order));
    }
    // Order 1 sums the distances themselves, so it has no power to underflow
    // and tells whether the diagrams differ at all.
    if order > 1.0
        && total < POWER_SUM_FLOOR
        && wasserstein_with_options(dgm1, dgm2, 1.0, internal_p, opts)?.distance != 0.0
    {
        return Err(OtError::Unrepresentable(
            "the distances to the power order underflow: scale the diagrams up or lower order",
        ));
    }
    Ok(DiagramMatching {
        distance: musl_math::pow(total, 1.0 / order),
        matching,
    })
}

/// The refusal of a distance whose power `order` overflows.
fn power_overflow(order: f64) -> OtError {
    OtError::Unrepresentable(if order > 1.0 {
        "a distance to the power order overflows: scale the diagrams down or lower order"
    } else {
        "a distance overflows: scale the diagrams down"
    })
}

/// A sum of `q`-th powers below this (2⁻⁹⁴⁰) is not trusted. A power below
/// 2⁻¹⁰²² is rounded to a subnormal or to zero, an absolute error of at most
/// 2⁻¹⁰²² per term; over the 2²⁵ terms a dense problem can hold that is 2⁻⁹⁹⁷,
/// which is below one unit in the last place of any sum of at least 2⁻⁹⁴⁰.
pub const POWER_SUM_FLOOR: f64 = f64::from_bits((1023 - 940) << 52);

/// Exact bottleneck distance between two diagrams (`L_∞` ground metric).
///
/// `+∞` means only that the essential parts cannot be matched (different
/// numbers of essential points of a kind). A finite distance that a double
/// cannot hold (essential points about `1e308` apart) is
/// [`OtError::Unrepresentable`], as in [`wasserstein`]; distances between
/// finite points and to the diagonal never overflow.
pub fn bottleneck(dgm1: &[f64], dgm2: &[f64]) -> Result<DiagramMatching, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(11);
    let x = split(dgm1, "dgm1")?;
    let y = split(dgm2, "dgm2")?;
    let Some((gaps, mut matching)) = essential(&x, &y) else {
        return Ok(DiagramMatching {
            distance: f64::INFINITY,
            matching: Vec::new(),
        });
    };
    let ess = gaps.iter().fold(0.0_f64, |a, &g| a.max(g));
    // a gap between matched essential points that overflows is a finite
    // distance, not the +∞ of unmatched essential parts
    if !ess.is_finite() {
        return Err(power_overflow(1.0));
    }
    let (fin, pairs) = Bottleneck::new(&x.pts, &y.pts).solve();
    for (i, j) in pairs {
        matching.push((i.map(|i| x.idx[i]), j.map(|j| y.idx[j])));
    }
    Ok(DiagramMatching {
        distance: ess.max(fin),
        matching,
    })
}

const NONE: usize = usize::MAX;

/// `L_∞` distance, the exact expression every candidate value comes from.
#[inline]
fn linf(u: [f64; 2], v: [f64; 2]) -> f64 {
    (u[0] - v[0]).abs().max((u[1] - v[1]).abs())
}

/// `L_∞` distance to the diagonal. When `death − birth` overflows, each
/// coordinate is halved first; the two forms agree whenever the first is finite.
#[inline]
fn half_life(u: [f64; 2]) -> f64 {
    let h = (u[1] - u[0]) * 0.5;
    if h.is_finite() {
        h
    } else {
        u[1] * 0.5 - u[0] * 0.5
    }
}

/// 2-d tree over a fixed point set, for `L_∞` range queries that delete what
/// they report. Nodes are the medians of index ranges (the node of `[lo, hi)`
/// is `(lo + hi) / 2`), each with its subtree's bounding box and live count.
struct KdTree {
    /// Point at each node position.
    pts: Vec<[f64; 2]>,
    /// Input index of the point at each node position.
    ids: Vec<usize>,
    /// Bounding box `[min b, max b, min d, max d]` of each node's subtree.
    bbox: Vec<[f64; 4]>,
    parent: Vec<usize>,
    live: Vec<u32>,
    alive: Vec<bool>,
    /// Positions deleted since the last restore.
    deleted: Vec<usize>,
}

impl KdTree {
    fn new(points: &[[f64; 2]]) -> Self {
        let n = points.len();
        let mut ids: Vec<usize> = memory_phase::capacity_collect!(0..n);
        let mut t = KdTree {
            pts: memory_phase::capacity_repeat!([0.0; 2], n, (n) as u64),
            ids: Vec::new(),
            bbox: memory_phase::capacity_repeat!([0.0; 4], n, (n) as u64),
            parent: memory_phase::capacity_repeat!(NONE, n, (n) as u64),
            live: memory_phase::capacity_repeat!(0, n, (n) as u64),
            alive: memory_phase::capacity_repeat!(true, n, (n) as u64),
            deleted: Vec::new(),
        };
        t.build(points, &mut ids, 0, n, 0, NONE);
        for (k, &i) in ids.iter().enumerate() {
            t.pts[k] = points[i];
        }
        t.ids = ids;
        t
    }

    fn build(
        &mut self,
        points: &[[f64; 2]],
        ids: &mut [usize],
        lo: usize,
        hi: usize,
        axis: usize,
        parent: usize,
    ) {
        if lo >= hi {
            return;
        }
        let mid = (lo + hi) / 2;
        ids[lo..hi].select_nth_unstable_by(mid - lo, |&p, &q| {
            points[p][axis].total_cmp(&points[q][axis])
        });
        let mut bb = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &i in &ids[lo..hi] {
            let p = points[i];
            bb = [
                bb[0].min(p[0]),
                bb[1].max(p[0]),
                bb[2].min(p[1]),
                bb[3].max(p[1]),
            ];
        }
        self.bbox[mid] = bb;
        self.parent[mid] = parent;
        self.live[mid] = (hi - lo) as u32;
        self.build(points, ids, lo, mid, 1 - axis, mid);
        self.build(points, ids, mid + 1, hi, 1 - axis, mid);
    }

    fn delete_at(&mut self, k: usize) {
        self.alive[k] = false;
        self.deleted.push(k);
        let mut u = k;
        while u != NONE {
            self.live[u] -= 1;
            u = self.parent[u];
        }
    }

    /// Brings back every point deleted since the last restore.
    fn restore(&mut self) {
        while let Some(k) = self.deleted.pop() {
            self.alive[k] = true;
            let mut u = k;
            while u != NONE {
                self.live[u] += 1;
                u = self.parent[u];
            }
        }
    }

    /// Reports (input index) and deletes every live point within `L_∞`
    /// distance `r` of `q`.
    fn take_within(
        &mut self,
        q: [f64; 2],
        r: f64,
        out: &mut Vec<usize>,
        stack: &mut Vec<(usize, usize)>,
    ) {
        stack.clear();
        stack.push((0, self.pts.len()));
        while let Some((lo, hi)) = stack.pop() {
            if lo >= hi {
                continue;
            }
            let k = (lo + hi) / 2;
            if self.live[k] == 0 {
                continue;
            }
            let bb = self.bbox[k];
            // Safe pruning: by monotone rounding no point in the box is closer.
            let gap = (bb[0] - q[0])
                .max(q[0] - bb[1])
                .max(bb[2] - q[1])
                .max(q[1] - bb[3]);
            if gap > r {
                continue;
            }
            if self.alive[k] && linf(self.pts[k], q) <= r {
                out.push(self.ids[k]);
                self.delete_at(k);
            }
            stack.push((lo, k));
            stack.push((k + 1, hi));
        }
    }

    /// `L_∞` distance from `q` to the nearest point (all points, ignoring deletions).
    fn nearest(&self, q: [f64; 2], stack: &mut Vec<(usize, usize)>) -> f64 {
        let mut best = f64::INFINITY;
        stack.clear();
        stack.push((0, self.pts.len()));
        while let Some((lo, hi)) = stack.pop() {
            if lo >= hi {
                continue;
            }
            let k = (lo + hi) / 2;
            let bb = self.bbox[k];
            let gap = (bb[0] - q[0])
                .max(q[0] - bb[1])
                .max(bb[2] - q[1])
                .max(q[1] - bb[3]);
            if gap >= best {
                continue;
            }
            best = best.min(linf(self.pts[k], q));
            stack.push((lo, k));
            stack.push((k + 1, hi));
        }
        best
    }
}

/// One side of the Mendelsohn–Dulmage split: match every far point of `src`
/// (diagonal distance `> r`) into `dst` with edges `≤ r`.
struct OneSided {
    /// `mate_src[i]`: the `dst` point matched to `src` point `i`.
    mate_src: Vec<usize>,
    mate_dst: Vec<usize>,
}

impl OneSided {
    fn new(n: usize, m: usize) -> Self {
        Self {
            mate_src: memory_phase::capacity_repeat!(NONE, n, (n) as u64),
            mate_dst: memory_phase::capacity_repeat!(NONE, m, (m) as u64),
        }
    }
}

/// Exact bottleneck search over the finite parts.
struct Bottleneck<'a> {
    a: &'a [[f64; 2]],
    b: &'a [[f64; 2]],
    da: Vec<f64>,
    db: Vec<f64>,
    tree_a: KdTree,
    tree_b: KdTree,
    stack: Vec<(usize, usize)>,
    found: Vec<usize>,
    queue: Vec<usize>,
    parent: Vec<usize>,
}

impl<'a> Bottleneck<'a> {
    fn new(a: &'a [[f64; 2]], b: &'a [[f64; 2]]) -> Self {
        Self {
            a,
            b,
            da: memory_phase::capacity_collect!(a.iter().map(|&u| half_life(u))),
            db: memory_phase::capacity_collect!(b.iter().map(|&u| half_life(u))),
            tree_a: KdTree::new(a),
            tree_b: KdTree::new(b),
            stack: Vec::new(),
            found: Vec::new(),
            queue: Vec::new(),
            parent: memory_phase::capacity_repeat!(
                NONE,
                a.len().max(b.len()),
                (a.len().max(b.len())) as u64
            ),
        }
    }

    /// Smallest `r` and an optimal matching (finite indices).
    fn solve(&mut self) -> (f64, Vec<Pair>) {
        let (n, m) = (self.a.len(), self.b.len());
        let ub = self
            .da
            .iter()
            .chain(&self.db)
            .fold(0.0_f64, |s, &d| s.max(d));
        let (mut ab, mut ba) = (OneSided::new(n, m), OneSided::new(m, n));
        if n > 0 && m > 0 {
            // Every point goes to its diagonal or to some other-diagram point.
            let mut lb = 0.0_f64;
            for (pts, d, tree) in [
                (self.a, &self.da, &self.tree_b),
                (self.b, &self.db, &self.tree_a),
            ] {
                for (&u, &du) in pts.iter().zip(d) {
                    if du > lb {
                        lb = lb.max(du.min(tree.nearest(u, &mut self.stack)));
                    }
                }
            }
            // r* ≥ lb, and lb is a candidate value: test it first. The
            // matchings in `ab`, `ba` always belong to the smallest feasible
            // threshold tested so far (initially ub: nothing is far).
            if lb < ub && !self.feasible(lb, &mut ab, &mut ba) {
                let (mut lo, mut hi) = (lb, ub);
                // Bisect on values while the interval is wide…
                for _ in 0..64 {
                    let mid = lo + 0.5 * (hi - lo);
                    if !(hi - lo > 1e-2 * hi) || mid <= lo || mid >= hi {
                        break;
                    }
                    if self.feasible(mid, &mut ab, &mut ba) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                // …then binary-search the candidate values in (lo, hi]; r* is
                // one of them, so the last feasible test is at r*.
                let cands = self.candidates(lo, hi);
                let (mut l, mut h) = (0usize, cands.len());
                while l < h {
                    let mid = l + (h - l) / 2;
                    if self.feasible(cands[mid], &mut ab, &mut ba) {
                        h = mid;
                    } else {
                        l = mid + 1;
                    }
                }
            }
        }
        // The distance is the longest edge of the assembled matching.
        self.assemble(&ab, &ba)
    }

    /// Whether every far point on both sides can be matched at threshold `r`.
    /// Starts from the matchings in `ab`, `ba` (feasible at a larger `r`) and
    /// overwrites them only when `r` is feasible.
    fn feasible(&mut self, r: f64, ab: &mut OneSided, ba: &mut OneSided) -> bool {
        let mut t1 = OneSided {
            mate_src: ab.mate_src.clone(),
            mate_dst: ab.mate_dst.clone(),
        };
        let mut t2 = OneSided {
            mate_src: ba.mate_src.clone(),
            mate_dst: ba.mate_dst.clone(),
        };
        if self.one_sided(true, r, &mut t1) && self.one_sided(false, r, &mut t2) {
            *ab = t1;
            *ba = t2;
            true
        } else {
            false
        }
    }

    /// Augments `ms` until every far source point is matched; `false` as soon
    /// as one cannot be.
    fn one_sided(&mut self, a_side: bool, r: f64, ms: &mut OneSided) -> bool {
        let (src, dsrc, dst_tree) = if a_side {
            (self.a, &self.da, &mut self.tree_b)
        } else {
            (self.b, &self.db, &mut self.tree_a)
        };
        let dst = if a_side { self.b } else { self.a };
        // Keep only edges that are still within r and start at far points.
        for i in 0..src.len() {
            let j = ms.mate_src[i];
            if j != NONE && (dsrc[i] <= r || linf(src[i], dst[j]) > r) {
                ms.mate_src[i] = NONE;
                ms.mate_dst[j] = NONE;
            }
        }
        for root in 0..src.len() {
            if dsrc[root] <= r || ms.mate_src[root] != NONE {
                continue;
            }
            // BFS over alternating paths from `root`; the tree deletes every
            // destination point it hands out, so each is visited once.
            self.queue.clear();
            self.queue.push(root);
            let mut head = 0;
            let mut hit = NONE;
            'bfs: while head < self.queue.len() {
                let u = self.queue[head];
                head += 1;
                self.found.clear();
                dst_tree.take_within(src[u], r, &mut self.found, &mut self.stack);
                for &v in &self.found {
                    self.parent[v] = u;
                    let w = ms.mate_dst[v];
                    if w == NONE {
                        hit = v;
                        break 'bfs;
                    }
                    self.queue.push(w);
                }
            }
            dst_tree.restore();
            if hit == NONE {
                return false;
            }
            // Flip the path back to the root.
            let mut v = hit;
            loop {
                let u = self.parent[v];
                let next = ms.mate_src[u];
                ms.mate_src[u] = v;
                ms.mate_dst[v] = u;
                if u == root {
                    break;
                }
                v = next;
            }
        }
        true
    }

    /// Distinct candidate values in `(lo, hi]`, sorted: diagonal distances and
    /// point–point `L_∞` distances.
    fn candidates(&self, lo: f64, hi: f64) -> Vec<f64> {
        let mut out: Vec<f64> = memory_phase::capacity_collect!(self
            .da
            .iter()
            .chain(&self.db)
            .copied()
            .filter(|&d| d > lo && d <= hi));
        // A pair's distance is |Δb| or |Δd|: sweep each coordinate.
        for axis in 0..2 {
            let mut sorted: Vec<(f64, usize)> = memory_phase::capacity_collect!(self
                .b
                .iter()
                .enumerate()
                .map(|(j, p)| (p[axis], j)));
            sort_pairs(&mut sorted);
            let keys: Vec<f64> = memory_phase::capacity_collect!(sorted.iter().map(|p| p.0));
            let order: Vec<usize> = memory_phase::capacity_collect!(sorted.iter().map(|p| p.1));
            for &u in self.a {
                let x = u[axis];
                // generous slack for rounding; the exact test is below
                let s = 1e-9 * (x.abs() + hi);
                let ranges = [(x - hi - s, x - lo + s), (x + lo - s, x + hi + s)];
                for (from, to) in ranges {
                    let i0 = keys.partition_point(|&k| k < from);
                    let i1 = keys.partition_point(|&k| k <= to);
                    for &j in &order[i0..i1] {
                        let d = linf(u, self.b[j]);
                        if d > lo && d <= hi {
                            out.push(d);
                        }
                    }
                }
            }
        }
        let mut keyed: Vec<(f64, usize)> =
            memory_phase::capacity_collect!(out.into_iter().map(|d| (d, 0)));
        sort_pairs(&mut keyed);
        let mut out: Vec<f64> = memory_phase::capacity_collect!(keyed.into_iter().map(|p| p.0));
        out.dedup();
        out
    }

    /// Combines the two one-sided matchings into one matching that covers
    /// every far point of both sides (Mendelsohn–Dulmage): take the `a → b`
    /// matching everywhere except on the alternating paths that start at a
    /// far `b` it leaves uncovered, where the `b → a` edges are taken.
    fn assemble(&mut self, ab: &OneSided, ba: &OneSided) -> (f64, Vec<Pair>) {
        let (n, m) = (self.a.len(), self.b.len());
        let mut mate_a = ab.mate_src.clone();
        let mut mate_b = ab.mate_dst.clone();
        for t in 0..m {
            if ba.mate_src[t] == NONE || ab.mate_dst[t] != NONE {
                continue;
            }
            // t is matched only in ba: walk t —ba— a1 —ab— b1 —ba— a2 …
            let mut bj = t;
            loop {
                let ai = ba.mate_src[bj];
                if ai == NONE {
                    break;
                }
                let next = ab.mate_src[ai];
                mate_a[ai] = bj;
                mate_b[bj] = ai;
                if next == NONE {
                    break;
                }
                mate_b[next] = NONE;
                bj = next;
            }
        }
        let mut worst = 0.0_f64;
        let mut pairs = memory_phase::capacity_vec!(n + m, (n) as u64 + (m) as u64);
        for i in 0..n {
            let j = mate_a[i];
            if j != NONE {
                worst = worst.max(linf(self.a[i], self.b[j]));
                pairs.push((Some(i), Some(j)));
            } else {
                worst = worst.max(self.da[i]);
                pairs.push((Some(i), None));
            }
        }
        for j in 0..m {
            if mate_b[j] == NONE {
                worst = worst.max(self.db[j]);
                pairs.push((None, Some(j)));
            }
        }
        (worst, pairs)
    }
}
