//! Closed-form OT on the real line and sliced Wasserstein distances.
//!
//! For measures on ℝ with ground cost `|x − y|^p`, the optimal plan is the
//! monotone (quantile) coupling (Villani, *Topics in Optimal Transportation*,
//! 2003, Thm 2.18). `W_p^p = ∫₀¹ |F_α⁻¹(t) − F_β⁻¹(t)|^p dt`, which for discrete
//! measures is a merge of the two sorted supports — `O((n+m) log(n+m))`.
//!
//! Sliced Wasserstein (Rabin, Peyré, Delon, Bernot 2011; Bonneel, Rabin,
//! Peyré, Pfister 2015) averages this 1-D cost over projection directions.

use crate::util::check_weights;
use crate::OtError;

/// `W_p^p` between the discrete measures `Σ a_i δ_{x_i}` and `Σ b_j δ_{y_j}` on ℝ.
///
/// Weights are normalised to probability measures internally, so `a` and `b`
/// need not sum to one (they must have positive mass). Returns the transport
/// *cost* (`W_p` to the power `p`), matching POT's `wasserstein_1d`. `p` must
/// be finite and at least 1, the points finite ([`OtError::InvalidEntry`]),
/// and a cost that overflows is [`OtError::Unrepresentable`].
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
    let cost = sorted_cost(&atoms(x, a, "a")?, &atoms(y, b, "b")?, p);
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

/// Merge equal locations before normalising. Subtracting separately rounded
/// fractions (e.g. three fifths from 3/5) can otherwise send a spurious
/// residual across the next gap. Sum in support order on both sides.
fn atoms(x: &[f64], weights: &[f64], name: &'static str) -> Result<Vec<(f64, f64)>, OtError> {
    let mut atoms: Vec<_> =
        memory_phase::capacity_collect!(x.iter().copied().zip(weights.iter().copied()));
    atoms.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    // Compact in place so a projection needs just one buffer per measure.
    let (mut first, mut kept) = (0, 0);
    while first < atoms.len() {
        let mut end = first + 1;
        while end < atoms.len() && atoms[first].0 == atoms[end].0 {
            end += 1;
        }
        let mass = sum_weights(atoms[first..end].iter().map(|a| a.1));
        if mass > 0.0 {
            atoms[kept] = (atoms[first].0, mass);
            kept += 1;
        } else if !mass.is_finite() {
            return Err(OtError::InvalidWeights(name));
        }
        first = end;
    }
    atoms.truncate(kept);
    let total = sum_weights(atoms.iter().map(|a| a.1));
    if !total.is_finite() {
        return Err(OtError::InvalidWeights(name));
    }
    for atom in &mut atoms {
        atom.1 /= total;
    }
    Ok(atoms)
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

fn sorted_cost(x: &[(f64, f64)], y: &[(f64, f64)], p: f64) -> f64 {
    let mut i = 0;
    let mut j = 0;
    let mut ra = x[0].1;
    let mut rb = y[0].1;
    let mut cost = 0.0;
    let int_p = p == 1.0 || p == 2.0;
    loop {
        let w = ra.min(rb);
        if w > 0.0 {
            let dlt = (x[i].0 - y[j].0).abs();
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
        ra -= w;
        rb -= w;
        // Subtracting min(ra, rb) leaves at least one residual exactly zero;
        // advance whichever atom is exhausted (both, if equal). Every positive
        // residual is kept: a tiny mass can carry a large cost between
        // distant supports, so a mass tolerance (it was 1e-9) is no bound on
        // the error in the cost.
        if ra <= 0.0 {
            i += 1;
        }
        if rb <= 0.0 {
            j += 1;
        }
        if i == x.len() || j == y.len() {
            break;
        }
        if ra <= 0.0 {
            ra = x[i].1;
        }
        if rb <= 0.0 {
            rb = y[j].1;
        }
    }
    cost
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
        acc += (wasserstein_1d(&px, &py, a, b, p)? - acc) / (k + 1) as f64;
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
