//! Pairwise cost matrices between point clouds.

use crate::OtError;

/// Ground cost between two points.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Metric {
    /// `|x - y|_2^2` (the W₂ ground cost; default everywhere in this crate).
    #[default]
    SqEuclidean,
    /// `|x - y|_2` (the W₁ ground cost).
    Euclidean,
    /// The Minkowski distance `|x - y|_p = (Σ_k |x_k − y_k|^p)^{1/p}` for an
    /// exponent `p ≥ 1`, as SciPy's `cdist(metric='minkowski', p=p)` and
    /// POT's `ot.dist(metric='minkowski', p=p)` define it (`p = 1` is the
    /// cityblock distance, `p = 2` the Euclidean one). The `W_p` ground cost
    /// `|x − y|_p^p` is its p-th power, which the caller takes.
    Minkowski(f64),
}

/// Dense `n × m` cost matrix between `x` (`n` points, row-major, `d` columns)
/// and `y` (`m` points). The output has `n*m` entries, `C[i*m + j] = c(x_i, y_j)`.
///
/// Coordinates must be finite ([`OtError::InvalidEntry`] of `x` or `y`), a
/// Minkowski exponent finite and at least 1, and every cost representable:
/// points 10²⁰⁰ apart have a representable Euclidean distance, but their
/// squared distance gives [`OtError::Unrepresentable`].
pub fn pairwise(x: &[f64], y: &[f64], d: usize, metric: Metric) -> Result<Vec<f64>, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(9);
    if d == 0 {
        return Err(OtError::InvalidParameter {
            name: "d",
            value: 0.0,
            valid: "at least 1",
        });
    }
    if x.len() % d != 0 {
        return Err(OtError::Shape {
            expected: ((x.len() / d) * d) as u64,
            got: x.len(),
            what: "x",
        });
    }
    if y.len() % d != 0 {
        return Err(OtError::Shape {
            expected: ((y.len() / d) * d) as u64,
            got: y.len(),
            what: "y",
        });
    }
    let n = x.len() / d;
    let m = y.len() / d;
    if n == 0 || m == 0 {
        return Err(OtError::Empty("points"));
    }
    if let Metric::Minkowski(p) = metric {
        if !(p >= 1.0 && p.is_finite()) {
            return Err(OtError::InvalidParameter {
                name: "p",
                value: p,
                valid: "finite and ≥ 1",
            });
        }
    }
    // Every coordinate difference is at most reach = 2 max |coordinate|. The
    // largest value a row's computation forms: for the squared and the plain
    // Euclidean distance the sum of squares, at most d · reach² (the
    // Euclidean distance is its root, taken after); for the Minkowski
    // distance the distance itself, at most d^{1/p} · reach (|x − y|_p ≤
    // d^{1/p} |x − y|_∞), because `minkowski_row` scales every term into
    // [0, 1] before the power. Below half of f64::MAX nothing can overflow
    // and the rows need no check.
    let reach = 2.0 * coordinate_bound(x, "x")?.max(coordinate_bound(y, "y")?);
    let bound = match metric {
        Metric::Minkowski(p) => reach * (d as f64).powf(1.0 / p),
        _ => reach * reach * d as f64,
    };
    let check_rows = !(bound <= f64::MAX / 2.0);
    // Each row is computed in a buffer that stays in cache and appended, so
    // the n·m output is written once (no zero-fill pass first).
    let mut c = memory_phase::capacity_vec!(n.saturating_mul(m), (n) as u64 * (m) as u64);
    let mut row = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
    // y in structure-of-arrays form, `yt[k*m + j] = y_j[k]`: every row is
    // then a sweep over contiguous columns, which vectorises over `j`
    // (f64x2 on wasm). The coordinates are summed in order k = 0, 1, …, so
    // the values are the same as a per-pair loop.
    let mut yt = memory_phase::capacity_repeat!(0.0, d * m, (d) as u64 * (m) as u64);
    for (j, yj) in y.chunks_exact(d).enumerate() {
        for (k, &v) in yj.iter().enumerate() {
            yt[k * m + j] = v;
        }
    }
    for xi in x.chunks_exact(d) {
        let row = &mut row[..];
        match metric {
            Metric::SqEuclidean | Metric::Euclidean => {
                sq_dist_row(xi, &yt, row);
                if metric == Metric::Euclidean {
                    for (j, o) in row.iter_mut().enumerate() {
                        // A subnormal square can lose most or all of the
                        // distance. The norm may also fit when its square does not.
                        *o = if o.is_normal() {
                            o.sqrt()
                        } else {
                            scaled_distance(xi, &yt, j, m, 2.)
                        };
                    }
                } else {
                    // Several individually rounded-to-zero squares can still
                    // add up to a representable subnormal squared distance.
                    for (j, o) in row.iter_mut().enumerate() {
                        if *o < f64::MIN_POSITIVE {
                            let norm = scaled_distance(xi, &yt, j, m, 2.);
                            *o = norm * norm;
                            if *o == 0. && norm > 0. {
                                return Err(OtError::Unrepresentable(
                                    "a squared distance between points of x and y underflows: rescale the points",
                                ));
                            }
                        }
                    }
                }
            }
            Metric::Minkowski(p) => minkowski_row(xi, &yt, p, row),
        }
        if check_rows && row.iter().any(|v| !v.is_finite()) {
            return Err(overflow(metric));
        }
        c.extend_from_slice(row);
    }
    Ok(c)
}

/// The refusal of a cost that overflows.
fn overflow(metric: Metric) -> OtError {
    OtError::Unrepresentable(match metric {
        Metric::Euclidean | Metric::Minkowski(_) => {
            "a distance between points of x and y overflows: rescale the points"
        }
        _ => "a squared distance between points of x and y overflows: rescale the points",
    })
}

/// `max |v|` when every entry of `v` is finite, else
/// [`OtError::InvalidEntry`] at the first entry that is not. Four independent lanes,
/// so the scan vectorises (`x · 0` is 0 for a finite `x` and NaN otherwise).
/// Out of line: inlined for `x` and for `y` it cost 1.1 KB more wasm.
#[inline(never)]
fn coordinate_bound(v: &[f64], what: &'static str) -> Result<f64, OtError> {
    let (mut big, mut z) = ([0.0f64; 4], [0.0f64; 4]);
    let mut ch = v.chunks_exact(4);
    for q in &mut ch {
        for l in 0..4 {
            let a = q[l].abs();
            big[l] = if a > big[l] { a } else { big[l] };
            z[l] += q[l] * 0.0;
        }
    }
    let (mut b, mut t) = (big[0].max(big[1]).max(big[2].max(big[3])), 0.0);
    for &x in ch.remainder() {
        b = b.max(x.abs());
        t += x * 0.0;
    }
    if (z[0] + z[1] + z[2] + z[3] + t).is_nan() {
        let i = v.iter().position(|x| !x.is_finite()).unwrap_or(0);
        return Err(OtError::InvalidEntry {
            what,
            index: i as u64,
            value: v[i],
            valid: "finite",
        });
    }
    Ok(b)
}

/// `row_j = |x − y_j|_p` over the columns of `yt` (d × m), computed as
/// `T_j · (Σ_k (|x_k − y_kj| / T_j)^p)^{1/p}` with `T_j = max_k |x_k − y_kj|`,
/// the terms summed in coordinate order. Every term is at most 1 and their
/// sum at most d, so no intermediate overflows or underflows where the
/// distance does not: the plain sum `Σ_k |x_k − y_kj|^p` is `∞` at distance
/// 1.1 for p = 10⁴ and 0 at distance 0.9, where these distances are 1.1 and
/// 0.9. With one coordinate, or `T_j = 0`, the distance is `T_j` (no powers).
/// A coordinate difference that overflows makes the entry `∞` or NaN, which
/// the caller's row check reports. One pair at a time, without the
/// vectorised column sweeps of the other metrics: those cost 3 KB of wasm
/// here, and the powers dominate the time anyway.
#[inline(never)]
fn minkowski_row(x: &[f64], yt: &[f64], p: f64, row: &mut [f64]) {
    let m = row.len();
    for (j, o) in row.iter_mut().enumerate() {
        *o = scaled_distance(x, yt, j, m, p);
    }
}

fn scaled_distance(x: &[f64], yt: &[f64], j: usize, m: usize, p: f64) -> f64 {
    let diff = |k: usize| (x[k] - yt[k * m + j]).abs();
    let mut top = 0.0;
    for k in 0..x.len() {
        let a = diff(k);
        if a > top {
            top = a;
        }
    }
    if top > 0.0 && x.len() > 1 {
        let mut s = 0.0;
        for k in 0..x.len() {
            s += (diff(k) / top).powf(p);
        }
        top * s.powf(1.0 / p)
    } else {
        top
    }
}

/// `row_j = Σ_k (x_k − y_kj)²` over the columns of `yt` (d × m), summed in
/// coordinate order; one pass for `d ≤ 3`, one pass per coordinate above.
fn sq_dist_row(x: &[f64], yt: &[f64], row: &mut [f64]) {
    let m = row.len();
    match *x {
        [x0] => {
            for (o, &a) in row.iter_mut().zip(&yt[..m]) {
                let t = x0 - a;
                *o = t * t;
            }
        }
        [x0, x1] => {
            let (y0, y1) = (&yt[..m], &yt[m..2 * m]);
            for ((o, &a), &b) in row.iter_mut().zip(y0).zip(y1) {
                let (t0, t1) = (x0 - a, x1 - b);
                *o = t0 * t0 + t1 * t1;
            }
        }
        [x0, x1, x2] => {
            let (y0, y1, y2) = (&yt[..m], &yt[m..2 * m], &yt[2 * m..3 * m]);
            for (((o, &a), &b), &e) in row.iter_mut().zip(y0).zip(y1).zip(y2) {
                let (t0, t1, t2) = (x0 - a, x1 - b, x2 - e);
                *o = t0 * t0 + t1 * t1 + t2 * t2;
            }
        }
        _ => {
            for (k, &xk) in x.iter().enumerate() {
                let yk = &yt[k * m..(k + 1) * m];
                if k == 0 {
                    for (o, &v) in row.iter_mut().zip(yk) {
                        let t = xk - v;
                        *o = t * t;
                    }
                } else {
                    for (o, &v) in row.iter_mut().zip(yk) {
                        let t = xk - v;
                        *o += t * t;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqeuclidean_matches_hand_computed() {
        let x = [0.0, 0.0, 1.0, 0.0];
        let y = [0.0, 1.0];
        let c = pairwise(&x, &y, 2, Metric::SqEuclidean).unwrap();
        assert_eq!(c, vec![1.0, 2.0]);
        let e = pairwise(&x, &y, 2, Metric::Euclidean).unwrap();
        assert!((e[1] - 2f64.sqrt()).abs() < 1e-15);
        let m1 = pairwise(&x, &y, 2, Metric::Minkowski(1.0)).unwrap();
        assert_eq!(m1, vec![1.0, 2.0]);
    }

    #[test]
    fn minkowski_is_the_p_norm_distance() {
        // (0,0) to (3,4): cityblock 7, Euclidean 5, p = 3: 91^{1/3}
        let o = [0.0, 0.0];
        let q = [3.0, 4.0];
        assert_eq!(pairwise(&o, &q, 2, Metric::Minkowski(1.0)), Ok(vec![7.0]));
        assert_eq!(pairwise(&o, &q, 2, Metric::Minkowski(2.0)), Ok(vec![5.0]));
        let c3 = pairwise(&o, &q, 2, Metric::Minkowski(3.0)).unwrap()[0];
        assert!((c3 - 91f64.powf(1.0 / 3.0)).abs() <= 4.0 * f64::EPSILON * c3);
        // in one dimension every p gives |x − y| (not its p-th power)
        assert_eq!(
            pairwise(&[1.0], &[3.0], 1, Metric::Minkowski(3.0)),
            Ok(vec![2.0])
        );
        // equal points (every coordinate difference 0) are at distance 0
        assert_eq!(
            pairwise(
                &[1.0, 2.0],
                &[1.0, 2.0, 1.0, 5.0],
                2,
                Metric::Minkowski(2.5)
            ),
            Ok(vec![0.0, 3.0])
        );
        // the terms are scaled into [0, 1]: no underflow below distance 1 and
        // no overflow above it for a large exponent (the plain sum is 0 and ∞)
        let near = pairwise(&[0.0, 0.0], &[0.9, 0.9], 2, Metric::Minkowski(1e4)).unwrap()[0];
        assert!((near - 0.9 * 2f64.powf(1e-4)).abs() <= 2.0 * f64::EPSILON);
        let far = pairwise(&[0.0, 0.0], &[1.1, 0.0], 2, Metric::Minkowski(1e4)).unwrap()[0];
        assert_eq!(far, 1.1);
    }

    #[test]
    fn every_dimension_matches_the_per_pair_sum() {
        // the vectorised rows give the same bits as the coordinate-order sum
        for d in 1..=6 {
            let x: Vec<f64> = (0..5 * d)
                .map(|e| ((e * 7) % 11) as f64 * 0.37 - 1.0)
                .collect();
            let y: Vec<f64> = (0..9 * d)
                .map(|e| ((e * 5) % 13) as f64 * 0.21 - 0.5)
                .collect();
            for metric in [
                Metric::SqEuclidean,
                Metric::Euclidean,
                Metric::Minkowski(1.5),
            ] {
                let c = pairwise(&x, &y, d, metric).unwrap();
                for i in 0..5 {
                    for j in 0..9 {
                        let t = |k: usize| x[i * d + k] - y[j * d + k];
                        let want = match metric {
                            Metric::Minkowski(_) if d == 1 => t(0).abs(),
                            Metric::Minkowski(p) => {
                                let top =
                                    (0..d)
                                        .map(|k| t(k).abs())
                                        .fold(0.0, |a, b| if b > a { b } else { a });
                                let mut s = 0.0;
                                for k in 0..d {
                                    s += (t(k).abs() / top).powf(p);
                                }
                                top * s.powf(1.0 / p)
                            }
                            _ => {
                                let mut s = 0.0;
                                for k in 0..d {
                                    s += t(k) * t(k);
                                }
                                if metric == Metric::Euclidean {
                                    s.sqrt()
                                } else {
                                    s
                                }
                            }
                        };
                        assert_eq!(c[i * 9 + j], want, "d {d} {metric:?} ({i},{j})");
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(pairwise(&[1.0, 2.0, 3.0], &[1.0, 2.0], 2, Metric::SqEuclidean).is_err());
        assert!(pairwise(&[], &[1.0], 1, Metric::SqEuclidean).is_err());
    }

    #[test]
    fn non_finite_coordinates_and_overflowing_costs_are_refused() {
        // the first non-finite coordinate is named, in the 4-lane part and the tail
        let mut x = vec![0.5; 9];
        for (at, bad) in [(2, f64::NAN), (5, f64::INFINITY), (8, f64::NEG_INFINITY)] {
            let mut xb = x.clone();
            xb[at] = bad;
            let e = pairwise(&xb, &x, 3, Metric::Euclidean).unwrap_err();
            assert!(
                matches!(e, OtError::InvalidEntry { what: "x", index, value, valid: "finite" } if index == at as u64 && value.to_bits() == bad.to_bits())
            );
            let e = pairwise(&x, &xb, 3, Metric::Euclidean).unwrap_err();
            assert!(matches!(e, OtError::InvalidEntry { what: "y", .. }));
        }
        // A representable norm can have an unrepresentable square.
        x[0] = 1e200;
        let squared = OtError::Unrepresentable(
            "a squared distance between points of x and y overflows: rescale the points",
        );
        for (a, b) in [(&x[..], &[0.0; 3][..]), (&[0.0; 3][..], &x[..])] {
            assert_eq!(pairwise(a, b, 3, Metric::SqEuclidean).unwrap_err(), squared);
            assert_eq!(pairwise(a, b, 3, Metric::Euclidean).unwrap()[0], 1e200);
        }
        assert!(matches!(
            pairwise(&[f64::MAX], &[-f64::MAX], 1, Metric::Euclidean),
            Err(OtError::Unrepresentable(_))
        ));
        let h = 2f64.powi(500);
        assert_eq!(
            pairwise(&[h], &[-h], 1, Metric::Euclidean),
            Ok(vec![2.0 * h])
        );
        // a Minkowski distance overflows only when the distance does: at
        // 10²⁰⁰ it is representable; d^{1/p} · 1e308 is not for d = 8, p = 2.5
        // (8^{0.4} = 2.3), is for d = 4 (4^{0.4} = 1.74); a coordinate
        // difference that overflows is refused in one dimension too
        let m = Metric::Minkowski(2.5);
        assert_eq!(pairwise(&x, &[0.0; 3], 3, m).unwrap()[0], 1e200);
        let big = |d: usize| pairwise(&vec![1e308; d], &vec![0.0; d], d, m);
        let distance = OtError::Unrepresentable(
            "a distance between points of x and y overflows: rescale the points",
        );
        assert_eq!(big(8).unwrap_err(), distance);
        assert!((big(4).unwrap()[0] / 1e308 - 4f64.powf(0.4)).abs() < 1e-15);
        assert_eq!(
            pairwise(&[1.5e308], &[-1.5e308], 1, m).unwrap_err(),
            distance
        );
        assert_eq!(
            pairwise(&[1.5e308, 0.0], &[-1.5e308, 0.0], 2, m).unwrap_err(),
            distance
        );
    }
}
