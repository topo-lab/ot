//! Closed-form OT on the real line and sliced Wasserstein distances.
//!
//! For measures on ℝ with ground cost `|x − y|^p`, the optimal plan is the
//! monotone (quantile) coupling (Villani, *Topics in Optimal Transportation*,
//! 2003, Thm 2.18). `W_p^p = ∫₀¹ |F_α⁻¹(t) − F_β⁻¹(t)|^p dt`, which for discrete
//! measures is a merge of the two sorted supports — `O((n+m) log(n+m))`.
//!
//! Sliced Wasserstein (Rabin, Peyré, Delon, Bernot 2011; Bonneel, Rabin,
//! Peyré, Pfister 2015) averages this 1-D cost over projection directions.

use crate::util::{check_weights, sort_pairs};
use crate::OtError;

/// `W_p^p` between the discrete measures `Σ a_i δ_{x_i}` and `Σ b_j δ_{y_j}` on ℝ.
///
/// Weights are normalised to probability measures internally, so `a` and `b`
/// need not sum to one (they must have positive mass). Returns the transport
/// *cost* (`W_p` to the power `p`), matching POT's `wasserstein_1d`. `p` must
/// be finite and at least 1, the points finite ([`OtError::InvalidEntry`]),
/// and a cost that overflows or underflows is [`OtError::Unrepresentable`].
pub fn wasserstein_1d(x: &[f64], y: &[f64], a: &[f64], b: &[f64], p: f64) -> Result<f64, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(12);
    if x.len() != a.len() {
        return Err(OtError::Shape {
            expected: a.len() as u64,
            got: x.len(),
            what: "x",
        });
    }
    if y.len() != b.len() {
        return Err(OtError::Shape {
            expected: b.len() as u64,
            got: y.len(),
            what: "y",
        });
    }
    check_exponent(p)?;
    check_weights(a, "a")?;
    check_weights(b, "b")?;
    for (v, what) in [(x, "x"), (y, "y")] {
        if let Some(i) = v.iter().position(|v| !v.is_finite()) {
            return Err(OtError::InvalidEntry {
                what,
                index: i as u64,
                value: v[i],
                valid: "finite",
            });
        }
    }
    if uniform(a) && uniform(b) {
        uniform_cost(&mut x.to_vec(), &mut y.to_vec(), a[0], b[0], p)
    } else {
        weighted_cost(x, y, a, b, p)
    }
}

fn weighted_cost(x: &[f64], y: &[f64], a: &[f64], b: &[f64], p: f64) -> Result<f64, OtError> {
    let ix = argsort(x);
    let iy = argsort(y);
    let left = atoms(&ix, x, a, "a")?;
    let right = atoms(&iy, y, b, "b")?;
    checked_cost(sorted_cost(left, right, p))
}

// The caller has already checked that the measure has positive total mass.
fn uniform(w: &[f64]) -> bool {
    w.iter().all(|&x| x == w[0])
}

// Within each measure every weight is the same. Sorting locations alone
// therefore gives the same groups of weights, including at duplicate points.
// A projection can be sorted in place before the next one overwrites it.
fn uniform_cost(x: &mut [f64], y: &mut [f64], a: f64, b: f64, p: f64) -> Result<f64, OtError> {
    let left = uniform_atoms(x, a, "a")?;
    let right = uniform_atoms(y, b, "b")?;
    checked_cost(sorted_cost(left, right, p))
}

fn uniform_atoms<'a>(
    x: &'a mut [f64],
    weight: f64,
    name: &'static str,
) -> Result<impl Iterator<Item = (f64, f64)> + 'a, OtError> {
    x.sort_unstable_by(f64::total_cmp);
    let groups = x
        .chunk_by(|x, y| x == y)
        .map(move |g| (g[0], sum_weights(g.iter().map(|_| weight))));
    normalize(groups, name)
}

fn checked_cost((cost, moved): (f64, bool)) -> Result<f64, OtError> {
    if cost == 0. && moved {
        return Err(OtError::Unrepresentable(
            "a cost |x − y|^p underflows: rescale the points or lower p",
        ));
    }
    if !cost.is_finite() {
        return Err(OtError::Unrepresentable(
            "a cost |x − y|^p overflows: rescale the points or lower p",
        ));
    }
    Ok(cost)
}

/// `p` must be finite and at least 1.
fn check_exponent(p: f64) -> Result<(), OtError> {
    if !(p >= 1.0 && p.is_finite()) {
        return Err(OtError::InvalidParameter {
            name: "p",
            value: p,
            valid: "finite and ≥ 1",
        });
    }
    Ok(())
}

/// Indices of `v` in increasing order (ties by index, i.e. a stable argsort).
fn argsort(v: &[f64]) -> Vec<usize> {
    let mut keyed: Vec<(f64, usize)> = memory_phase::capacity_collect!(v.iter().copied().zip(0..));
    sort_pairs(&mut keyed);
    memory_phase::capacity_collect!(keyed.into_iter().map(|p| p.1))
}

/// Merge equal locations before normalising. Subtracting three rounded
/// copies of 1/5 from 3/5 can otherwise send a residual across the next
/// gap. Stream the groups so neither projection needs a second copy.
fn atoms<'a>(
    order: &'a [usize],
    x: &'a [f64],
    weights: &'a [f64],
    name: &'static str,
) -> Result<impl Iterator<Item = (f64, f64)> + 'a, OtError> {
    let groups = order
        .chunk_by(|&i, &j| x[i] == x[j])
        .map(|group| (x[group[0]], sum_weights(group.iter().map(|&i| weights[i]))));
    normalize(groups, name)
}

fn normalize(
    groups: impl Iterator<Item = (f64, f64)> + Clone,
    name: &'static str,
) -> Result<impl Iterator<Item = (f64, f64)>, OtError> {
    let total = sum_weights(groups.clone().map(|(_, w)| w));
    if !total.is_finite() {
        return Err(OtError::InvalidWeights(name));
    }
    Ok(groups.map(move |(x, w)| (x, w / total)))
}

// Neumaier summation keeps small addends when a coincident group is permuted.
fn sum_weights(weights: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0., 0.);
    for w in weights {
        let t = sum + w;
        correction += if sum >= w {
            (sum - t) + w
        } else {
            (w - t) + sum
        };
        sum = t;
    }
    sum + correction
}

fn sorted_cost(
    mut x: impl Iterator<Item = (f64, f64)>,
    mut y: impl Iterator<Item = (f64, f64)>,
    p: f64,
) -> (f64, bool) {
    let (mut left, mut right) = (x.next(), y.next());
    let mut cost = 0.0;
    let mut moved = false;
    let int_p = p == 1.0 || p == 2.0;
    while let (Some((a, ra)), Some((b, rb))) = (left, right) {
        let w = ra.min(rb);
        if w > 0.0 {
            let dlt = (a - b).abs();
            moved |= dlt != 0.;
            cost += w * if int_p {
                if p == 1.0 {
                    dlt
                } else {
                    dlt * dlt
                }
            } else {
                dlt.powf(p)
            };
        }
        // Never discard a positive residual: even a tiny mass can
        // contribute a large cost between distant supports.
        left = if ra == w { x.next() } else { Some((a, ra - w)) };
        right = if rb == w { y.next() } else { Some((b, rb - w)) };
    }
    (cost, moved)
}

/// Sliced Wasserstein distance between point clouds in ℝ^d.
///
/// `projections` is `l × d` row-major (one unit direction per row). Returns
/// `( (1/l) Σ_l W_p^p(P_l# α, P_l# β) )^{1/p}`, matching POT's
/// `sliced_wasserstein_distance`; the mean is taken incrementally, so
/// representable costs do not overflow in their sum. Callers who want random directions should
/// draw them (e.g. Gaussian, normalised) and pass them in: this crate has no
/// RNG dependency and results must be reproducible across CPU and GPU.
pub fn sliced_wasserstein(
    x: &[f64],
    y: &[f64],
    d: usize,
    a: &[f64],
    b: &[f64],
    projections: &[f64],
    p: f64,
) -> Result<f64, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(13);
    if d == 0 {
        return Err(OtError::InvalidParameter {
            name: "d",
            value: 0.0,
            valid: "at least 1",
        });
    }
    let n = a.len();
    let m = b.len();
    if x.len() as u64 != crate::util::matrix_len(n, d) {
        return Err(OtError::Shape {
            expected: crate::util::matrix_len(n, d),
            got: x.len(),
            what: "x",
        });
    }
    if y.len() as u64 != crate::util::matrix_len(m, d) {
        return Err(OtError::Shape {
            expected: crate::util::matrix_len(m, d),
            got: y.len(),
            what: "y",
        });
    }
    if projections.is_empty() || projections.len() % d != 0 {
        return Err(OtError::Shape {
            expected: d as u64,
            got: projections.len(),
            what: "projections",
        });
    }
    check_exponent(p)?;
    check_weights(a, "a")?;
    check_weights(b, "b")?;
    let equal_weights = uniform(a) && uniform(b);
    let l = projections.len() / d;
    let mut px = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
    let mut py = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
    let mut acc = 0.0;
    for k in 0..l {
        let dir = &projections[k * d..(k + 1) * d];
        for i in 0..n {
            px[i] = dot(&x[i * d..(i + 1) * d], dir);
        }
        for j in 0..m {
            py[j] = dot(&y[j * d..(j + 1) * d], dir);
        }
        if px.iter().chain(&py).any(|v| !v.is_finite()) {
            return Err(OtError::Unrepresentable(
                "a projection of the points overflows: rescale the points or the projections",
            ));
        }
        // each W_p^p is finite (else the `?` returned), and so is their mean
        let cost = if equal_weights {
            uniform_cost(&mut px, &mut py, a[0], b[0], p)?
        } else {
            weighted_cost(&px, &py, a, b, p)?
        };
        acc += (cost - acc) / (k + 1) as f64;
    }
    Ok(acc.powf(1.0 / p))
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for k in 0..a.len() {
        s += a[k] * b[k];
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_weights_match_the_indexed_merge() {
        for n in 1..=65 {
            let x: Vec<_> = (0..n).map(|i| ((i * 19) % 13) as f64).collect();
            let y = [2.0, -0.0, 0.0, -3.0, -3.0, 2.0, 1.5];
            let a = vec![0.2; n];
            let b = [0.7; 7];
            for p in [1.0, 2.0, 1.25] {
                let reference = weighted_cost(&x, &y, &a, &b, p).unwrap();
                let actual = wasserstein_1d(&x, &y, &a, &b, p).unwrap();
                assert_eq!(actual.to_bits(), reference.to_bits());
            }
        }
    }

    #[test]
    fn dirac_shift() {
        // Two Diracs 3 apart: W_p^p = 3^p.
        assert!((wasserstein_1d(&[0.0], &[3.0], &[1.0], &[1.0], 2.0).unwrap() - 9.0).abs() < 1e-14);
        assert!((wasserstein_1d(&[0.0], &[3.0], &[1.0], &[1.0], 1.0).unwrap() - 3.0).abs() < 1e-14);
    }

    #[test]
    fn uniform_to_uniform_translation() {
        // Uniform on {0,1,2} vs {1,2,3}: monotone map shifts by 1 → cost 1.
        let x = [2.0, 0.0, 1.0];
        let y = [3.0, 1.0, 2.0];
        let w = [1.0 / 3.0; 3];
        assert!((wasserstein_1d(&x, &y, &w, &w, 2.0).unwrap() - 1.0).abs() < 1e-14);
    }

    #[test]
    fn unequal_supports_split_mass() {
        // a = δ_0 ; b = ½ δ_{-1} + ½ δ_{1}: cost = ½·1 + ½·1 = 1 for p=2.
        let c = wasserstein_1d(&[0.0], &[-1.0, 1.0], &[1.0], &[0.5, 0.5], 2.0).unwrap();
        assert!((c - 1.0).abs() < 1e-14);
    }

    #[test]
    fn unnormalised_weights_are_normalised() {
        let c1 = wasserstein_1d(&[0.0, 1.0], &[0.5], &[1.0, 1.0], &[1.0], 1.0).unwrap();
        let c2 = wasserstein_1d(&[0.0, 1.0], &[0.5], &[5.0, 5.0], &[7.0], 1.0).unwrap();
        assert!((c1 - 0.5).abs() < 1e-14 && (c1 - c2).abs() < 1e-14);
    }
}
