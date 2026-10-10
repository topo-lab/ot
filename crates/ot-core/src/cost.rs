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
    /// `|x - y|_p^p` for a general Minkowski exponent `p ≥ 1`.
    MinkowskiP(f64),
}

/// Dense `n × m` cost matrix between `x` (`n` points, row-major, `d` columns)
/// and `y` (`m` points). The output has `n*m` entries, `C[i*m + j] = c(x_i, y_j)`.
///
/// Coordinates must be finite (`InvalidParameter("x" | "y", value)`), a
/// Minkowski exponent finite and at least 1, and every cost representable:
/// a cost that overflows (points 10²⁰⁰ apart) is `InvalidCost`, not `∞`.
pub fn pairwise(x: &[f64], y: &[f64], d: usize, metric: Metric) -> Result<Vec<f64>, OtError> {
    if d == 0 {
        return Err(OtError::InvalidParameter("d", 0.0));
    }
    if x.len() % d != 0 {
        return Err(OtError::Shape {
            expected: (x.len() / d) * d,
            got: x.len(),
            what: "x",
        });
    }
    if y.len() % d != 0 {
        return Err(OtError::Shape {
            expected: (y.len() / d) * d,
            got: y.len(),
            what: "y",
        });
    }
    let n = x.len() / d;
    let m = y.len() / d;
    if n == 0 || m == 0 {
        return Err(OtError::Empty("points"));
    }
    if let Metric::MinkowskiP(p) = metric {
        if !(p >= 1.0 && p.is_finite()) {
            return Err(OtError::InvalidParameter("p", p));
        }
    }
    // No cost exceeds d · (2 max |coordinate|)^q (q = 2, or p): below half of
    // f64::MAX nothing can overflow and the rows need no check.
    let reach = 2.0 * coordinate_bound(x, "x")?.max(coordinate_bound(y, "y")?);
    let bound = match metric {
        Metric::MinkowskiP(p) => reach.powf(p),
        _ => reach * reach,
    } * d as f64;
    let check_rows = !(bound <= f64::MAX / 2.0);
    // Each row is computed in a buffer that stays in cache and appended, so
    // the n·m output is written once (no zero-fill pass first).
    let mut c = Vec::with_capacity(n * m);
    let mut row = vec![0.0; m];
    // y in structure-of-arrays form, `yt[k*m + j] = y_j[k]`: every row is
    // then a sweep over contiguous columns, which vectorises over `j`
    // (f64x2 on wasm). The coordinates are summed in order k = 0, 1, …, so
    // the values are the same as a per-pair loop.
    let mut yt = vec![0.0; d * m];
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
                    for o in row.iter_mut() {
                        *o = o.sqrt();
                    }
                }
            }
            Metric::MinkowskiP(p) => {
                for (k, &xk) in xi.iter().enumerate() {
                    let yk = &yt[k * m..(k + 1) * m];
                    for (o, &v) in row.iter_mut().zip(yk) {
                        let t = (xk - v).abs().powf(p);
                        *o = if k == 0 { t } else { *o + t };
                    }
                }
            }
        }
        if check_rows && row.iter().any(|v| !v.is_finite()) {
            return Err(OtError::InvalidCost);
        }
        c.extend_from_slice(row);
    }
    Ok(c)
}

/// `max |v|` when every entry of `v` is finite, else
/// `InvalidParameter(what, first non-finite entry)`. Four independent lanes,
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
        let bad = v.iter().find(|x| !x.is_finite()).copied();
        return Err(OtError::InvalidParameter(what, bad.unwrap_or(f64::NAN)));
    }
    Ok(b)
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
        let m1 = pairwise(&x, &y, 2, Metric::MinkowskiP(1.0)).unwrap();
        assert_eq!(m1, vec![1.0, 2.0]);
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
                Metric::MinkowskiP(1.5),
            ] {
                let c = pairwise(&x, &y, d, metric).unwrap();
                for i in 0..5 {
                    for j in 0..9 {
                        let mut s = 0.0;
                        for k in 0..d {
                            let t = x[i * d + k] - y[j * d + k];
                            s += match metric {
                                Metric::MinkowskiP(p) => t.abs().powf(p),
                                _ => t * t,
                            };
                        }
                        let want = if metric == Metric::Euclidean {
                            s.sqrt()
                        } else {
                            s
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
            assert!(matches!(e, OtError::InvalidParameter("x", v) if v.to_bits() == bad.to_bits()));
            let e = pairwise(&x, &xb, 3, Metric::Euclidean).unwrap_err();
            assert!(matches!(e, OtError::InvalidParameter("y", _)));
        }
        // costs that overflow, for each metric; the same points scaled down are fine
        x[0] = 1e200;
        for metric in [
            Metric::SqEuclidean,
            Metric::Euclidean,
            Metric::MinkowskiP(2.5),
        ] {
            assert_eq!(
                pairwise(&x, &[0.0; 3], 3, metric).unwrap_err(),
                OtError::InvalidCost
            );
            assert_eq!(
                pairwise(&[0.0; 3], &x, 3, metric).unwrap_err(),
                OtError::InvalidCost
            );
        }
        let h = 2f64.powi(500);
        assert_eq!(
            pairwise(&[h], &[-h], 1, Metric::Euclidean),
            Ok(vec![2.0 * h])
        );
        // a large exponent overflows only beyond distance 1
        assert_eq!(
            pairwise(&[0.0], &[0.9], 1, Metric::MinkowskiP(1e4)).unwrap()[0],
            0.9f64.powf(1e4)
        );
        assert_eq!(
            pairwise(&[0.0], &[1.1], 1, Metric::MinkowskiP(1e4)).unwrap_err(),
            OtError::InvalidCost
        );
    }
}
