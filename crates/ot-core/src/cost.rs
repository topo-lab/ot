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
        if !(p >= 1.0) {
            return Err(OtError::InvalidParameter("p", p));
        }
    }
    let mut c = vec![0.0; n * m];
    for i in 0..n {
        let xi = &x[i * d..(i + 1) * d];
        let row = &mut c[i * m..(i + 1) * m];
        for (j, out) in row.iter_mut().enumerate() {
            let yj = &y[j * d..(j + 1) * d];
            *out = match metric {
                Metric::SqEuclidean => sq_dist(xi, yj),
                Metric::Euclidean => sq_dist(xi, yj).sqrt(),
                Metric::MinkowskiP(p) => xi
                    .iter()
                    .zip(yj)
                    .map(|(a, b)| (a - b).abs().powf(p))
                    .sum::<f64>(),
            };
        }
    }
    Ok(c)
}

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    // Written as a plain loop so LLVM can vectorise it (simd128 on wasm).
    let mut s = 0.0;
    for k in 0..a.len() {
        let t = a[k] - b[k];
        s += t * t;
    }
    s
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
    fn rejects_bad_shapes() {
        assert!(pairwise(&[1.0, 2.0, 3.0], &[1.0, 2.0], 2, Metric::SqEuclidean).is_err());
        assert!(pairwise(&[], &[1.0], 1, Metric::SqEuclidean).is_err());
    }
}
