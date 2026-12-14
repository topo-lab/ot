//! Over-relaxed scaling updates with a monotone safeguard, shared by the
//! scaling solvers (balanced Sinkhorn, KL-unbalanced Sinkhorn, IBP).
//!
//! Thibault, Chizat, Dossal, Papadakis 2021 (*Overrelaxed Sinkhorn–Knopp
//! Algorithm for Regularized Optimal Transport*, Algorithms 14(5):143,
//! arXiv:1711.01851): replace a scaling update `u ← u*` by
//! `u ← u^{1−ω} (u*)^ω`, i.e. `x ← x + ω (x* − x)` in `x = ln u`, with
//! `ω ∈ [1, 2)`. The fixed points are unchanged. Near the solution plain
//! Sinkhorn contracts at a rate `λ < 1`; the alternating updates are a block
//! Gauss–Seidel iteration on a 2-cyclic, consistently ordered linearisation,
//! so Young's SOR theory gives the rate `ω − 1` at
//! `ω* = 2/(1 + √(1 − λ))` (Young 1971, *Iterative Solution of Large Linear
//! Systems*, Thm. 6-2.2; applied to Sinkhorn by Lehmann, von Renesse,
//! Sambale, Uschmajew 2021, *A note on overrelaxation in the Sinkhorn
//! algorithm*, Optim. Lett. 16:2209–2220, arXiv:2012.12562).
//!
//! **Safeguard (monotone dual ascent).** Every half-step of these solvers
//! maximises a separable concave function of the log-scaling coordinates
//! (the entropic dual objective with the other side fixed), one coordinate at
//! a time. A coordinate takes the relaxed step only if that step does not
//! decrease its term ([`gain`]); otherwise it takes the plain step, whose
//! gain is never negative. So the dual objective increases at every
//! half-step for any choice of `ω`, which is Thibault et al.'s Lyapunov
//! argument for global convergence, applied coordinate-wise; `ω` only sets
//! the speed. The callers' stopping rules are unchanged.
//!
//! **Choice of ω** ([`Relax`]). Each solve starts with plain steps and
//! estimates `λ` from the ratio of successive errors; once two consecutive
//! ratios agree within 10 %, `ω = min(ω_max, 2/(1 + √(1 − λ)))`. If the error
//! then goes 10 sweeps without a new minimum, `ω` returns to 1 and is
//! re-estimated.

use crate::fastmath::ExpK;

/// Upper bound on ω. The safeguard's band test below needs `ω ≤ 1.9`.
pub(crate) const OMEGA_MAX: f64 = 1.9;

/// Change of `x − e^x s` (scaled by the caller's weight) when `x = ln u`
/// moves by `ln p`, written with `r = u s`: `ln p − r (p − 1)`.
///
/// For the relaxed step `p = r^{−ω}`, `L = ln r`: `ψ = r − r^{1−ω} − ωL`,
/// `ψ = L²(ω − ω²/2) + L³(1 − (1−ω)³)/6 + O(L⁴)`. For `ω ≤ 1.9` and
/// `|L| < 0.1` the quadratic term dominates and `ψ > 0`; the direct formula
/// would cancel there, so it is only evaluated outside that band.
#[inline]
pub(crate) fn gain(l: f64, r: f64, p: f64, omega: f64) -> bool {
    l.abs() < 0.1 || r * (1.0 - p) - omega * l >= 0.0
}

/// The safeguarded relaxed update of one scaling `x` whose plain update is
/// `1/s`: `x (x s)^{−ω}` when that increases the dual term, else `1/s`.
/// `omega == 1` returns `1/s` exactly (the plain iteration, bit for bit).
/// Called once per row or column of a sweep, not per kernel entry, so it is
/// kept out of line: one copy in the wasm binary instead of one per caller.
#[inline(never)]
pub(crate) fn step(x: f64, s: f64, omega: f64, ek: &ExpK) -> f64 {
    if omega == 1.0 {
        return 1.0 / s;
    }
    let r = x * s;
    let d = r - 1.0;
    if d.abs() <= 0.001 && omega > 1.0 && omega <= OMEGA_MAX {
        // Near the fixed point, evaluate (1+d)^(-omega) directly. The
        // fifth-degree binomial has remainder < 7.1e-18 on this band for
        // 1 < omega <= 1.9 (the sixth rising-factorial coefficient is < 7,
        // and successive tail terms have magnitude ratio < 0.00113).
        // Sterbenz's lemma makes r-1 exact here. This avoids a logarithm
        // and exponential without weakening the dual-ascent safeguard:
        // |ln(r)| < 0.00101 is inside gain's proven |ln(r)| < 0.1 band.
        let p = 1.0
            - omega
                * d
                * (1.0
                    - (omega + 1.0)
                        * d
                        * 0.5
                        * (1.0
                            - (omega + 2.0) * d / 3.0
                                * (1.0
                                    - (omega + 3.0) * d * 0.25 * (1.0 - (omega + 4.0) * d * 0.2))));
        return x * p;
    }
    let l = r.ln();
    let p = ek.exp(-omega * l);
    if gain(l, r, p, omega) {
        x * p
    } else {
        1.0 / s
    }
}

/// Safeguard for the KL-unbalanced update (`crate::unbalanced`): whether the
/// relaxed step `f ← f + ω (f* − f)` does not decrease the row's dual term
/// `−ρ e^{−f/ρ} − ε e^{f/ε} S`, given `y = (f* − f)/ε` and `κ = ε/ρ`
/// (`κ = 0` for `ρ = ∞`). Using the stationarity of `f*`, the gain divided by
/// the positive factor `ε e^{f/ε} S` is
/// `G = −e^{y(1+κ)} expm1(−ωκy)/κ − expm1(ωy)` (`ωy e^y − expm1(ωy)` at
/// `κ = 0`), `G = ω(1+κ)(1 − ω/2) y² + O(y³)`. Below `|y| = 1e-12` the two
/// terms cancel to rounding and the quadratic term decides (`G > 0`);
/// overflow gives `NaN` and the plain step.
#[inline]
pub(crate) fn gain_kl(y: f64, omega: f64, kappa: f64) -> bool {
    if y.abs() < 1e-12 {
        return true;
    }
    let t1 = if kappa > 0.0 {
        -(y * (1.0 + kappa)).exp() * (-omega * kappa * y).exp_m1() / kappa
    } else {
        omega * y * y.exp()
    };
    t1 - (omega * y).exp_m1() >= 0.0
}

/// Adaptive ω for one solve (see the module notes).
#[derive(Clone, Debug)]
pub(crate) struct Relax {
    omega: f64,
    prev: f64,
    ratio: f64,
    best: f64,
    since_best: usize,
}

impl Relax {
    pub(crate) fn new() -> Self {
        Self {
            omega: 1.0,
            prev: f64::INFINITY,
            ratio: f64::NAN,
            best: f64::INFINITY,
            since_best: 0,
        }
    }

    /// The relaxation parameter for the next sweep.
    pub(crate) fn omega(&self) -> f64 {
        self.omega
    }

    /// Record the error of the iterate the next sweep starts from.
    pub(crate) fn observe(&mut self, err: f64) {
        let rho = err / self.prev;
        self.prev = err;
        if err < self.best {
            self.best = err;
            self.since_best = 0;
        } else {
            self.since_best += 1;
        }
        let in_range = rho > 0.0 && rho < 1.0;
        let steady = in_range && (rho - self.ratio).abs() <= 0.1 * rho;
        self.ratio = if in_range { rho } else { f64::NAN };
        if self.omega != 1.0 && self.since_best >= 10 {
            self.omega = 1.0;
            self.ratio = f64::NAN;
            self.since_best = 0;
            return;
        }
        let w = self.omega;
        // A rate at or below ω − 1 is not a real eigenvalue of the relaxed
        // iteration (it is an oscillation or a transient): no information.
        if steady && rho > 1.05 * (w - 1.0) {
            // Young's relation for 2-cyclic SOR, (μ + ω − 1)² = ω² λ μ, read
            // backwards: the plain rate λ implied by the observed rate μ at
            // the current ω (λ = μ at ω = 1). Once ω ≥ ω*, |μ| = ω − 1 and
            // this returns ω itself, so ω only grows towards ω*.
            let lam = ((rho + w - 1.0) * (rho + w - 1.0) / (w * w * rho)).min(1.0);
            let target = (2.0 / (1.0 + (1.0 - lam).sqrt())).min(OMEGA_MAX);
            if target > w {
                self.omega = target;
                self.since_best = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_unit_relaxation_matches_high_precision_powers() {
        let ek = ExpK::new();
        // (r, omega, r^(-omega)), rounded from 70-digit Decimal arithmetic
        // on the exact binary64 inputs; endpoints and tiny displacements.
        let cases: &[(f64, f64, f64)] = &[
            (0.999, 1.00001, 1.0010010110160195),
            (0.999, 1.3, 1.0013014966462697),
            (0.999, 1.9, 1.0019027585858926),
            (0.99999999, 1.00001, 1.0000000100001),
            (0.99999999, 1.3, 1.0000000130000002),
            (0.99999999, 1.9, 1.0000000190000005),
            (1.00000001, 1.00001, 0.9999999899999001),
            (1.00000001, 1.3, 0.9999999870000003),
            (1.00000001, 1.9, 0.9999999810000004),
            (1.001, 1.00001, 0.9990009890159809),
            (1.001, 1.3, 0.9987014933572661),
            (1.001, 1.9, 0.9981027514228824),
        ];
        for &(r, omega, expected) in cases {
            let got = step(1.0, r, omega, &ek);
            assert!(
                got.to_bits().abs_diff(expected.to_bits()) <= 1,
                "r {r} omega {omega}: {got} vs {expected}"
            );
        }
        // Away from the band, including invalid products, keep the original
        // safeguarded log/exp calculation. The plain step stays exact.
        for &r in &[0.0, 0.998, 1.002, 1e-100, 1e100, f64::INFINITY] {
            for &omega in &[1.1, 1.5, OMEGA_MAX] {
                let l = r.ln();
                let p = ek.exp(-omega * l);
                let expected = if gain(l, r, p, omega) { p } else { 1.0 / r };
                assert_eq!(step(1.0, r, omega, &ek).to_bits(), expected.to_bits());
            }
        }
        for &r in &[0.999, 1.0, 1.001] {
            assert_eq!(step(1.0, r, 1.0, &ek), 1.0 / r);
        }
    }

    #[test]
    fn relaxed_steps_never_decrease_the_dual_term() {
        let ek = ExpK::new();
        // φ(x) = x − e^x s, with u = e^x: the step from u to step(u, s) must not decrease φ.
        let phi = |u: f64, s: f64| u.ln() - u * s;
        for &omega in &[1.0, 1.3, 1.6, 1.9] {
            for k in 0..400 {
                let u = (k as f64 * 0.37 - 70.0).exp();
                for &s in &[1e-30, 1e-8, 0.3, 1.0, 1.7, 1e5, 1e25] {
                    let un = step(u, s, omega, &ek);
                    let d = phi(un, s) - phi(u, s);
                    let scale = 1e-12 * (phi(u, s).abs() + 1.0);
                    assert!(d >= -scale, "ω {omega} u {u:e} s {s:e}: Δφ {d:e}");
                }
            }
            // a plain step lands on the maximiser
            assert_eq!(step(2.0, 0.25, 1.0, &ek), 4.0);
        }
        // relaxed beyond the maximiser near the fixed point (|L| < 0.1) …
        let un = step(1.0, 1.01, 1.5, &ek);
        assert!(un < 1.0 / 1.01);
        // … and the plain step where the relaxed one would lose (u far too small, L < 0)
        let s = 1e-6;
        assert_eq!(step(1.0, s, 1.9, &ek), 1.0 / s);
    }

    #[test]
    fn kl_relaxed_steps_never_decrease_the_dual_term() {
        // ψ(f) = −ρ e^{−f/ρ} − ε e^{f/ε} S with its maximiser f* = −(ερ/(ε+ρ)) ln S
        for &(eps, rho) in &[
            (0.05f64, 1.0f64),
            (0.5, 0.01),
            (0.01, 100.0),
            (0.05, f64::INFINITY),
        ] {
            let kappa = if rho == f64::INFINITY { 0.0 } else { eps / rho };
            let psi = |f: f64, s: f64| {
                let pen = if rho == f64::INFINITY {
                    f
                } else {
                    -rho * (-f / rho).exp()
                };
                pen - eps * (f / eps).exp() * s
            };
            for &s in &[1e-6f64, 0.2, 1.0, 3.0, 1e4] {
                let fstar = if rho == f64::INFINITY {
                    -eps * s.ln()
                } else {
                    -(eps * rho / (eps + rho)) * s.ln()
                };
                for k in 0..81 {
                    let f = fstar + (k as f64 - 40.0) * 0.02;
                    for &omega in &[1.0, 1.4, 1.9] {
                        let y = (fstar - f) / eps;
                        let fnew = if gain_kl(y, omega, kappa) {
                            f + omega * (fstar - f)
                        } else {
                            fstar
                        };
                        let d = psi(fnew, s) - psi(f, s);
                        let scale = 1e-12 * (psi(f, s).abs() + 1.0);
                        assert!(
                            d >= -scale,
                            "ε {eps} ρ {rho} s {s} f {f}: ω {omega} Δψ {d:e}"
                        );
                    }
                }
                // the plain step is always accepted, tiny steps are accepted without evaluation
                assert!(gain_kl(0.3, 1.0, kappa) && gain_kl(1e-13, 1.9, kappa));
            }
        }
        // overflow → NaN → plain step
        assert!(!gain_kl(800.0, 1.9, 0.05));
    }

    #[test]
    fn omega_follows_the_observed_rate_and_backs_off() {
        // observe `k` errors decaying at `rate` after the last observed one, `e`
        let feed = |r: &mut Relax, e: f64, rate: f64, k: usize| {
            let mut e = e;
            for _ in 0..k {
                e *= rate;
                r.observe(e);
            }
            e
        };
        let mut r = Relax::new();
        assert_eq!(r.omega(), 1.0);
        r.observe(1.0);
        // plain decay at rate 0.96: ω* = 2/(1 + √0.04) = 1.666…
        let e = feed(&mut r, 1.0, 0.96, 2);
        let omega = r.omega();
        assert!((omega - 2.0 / 1.2).abs() < 1e-12, "{omega}");
        // at ω ≥ ω* the rate is ω − 1: no change; then a stall resets to plain steps
        let w = r.omega();
        feed(&mut r, e, w - 1.0, 5);
        assert_eq!(r.omega(), w);
        for _ in 0..10 {
            r.observe(1.0);
        }
        assert_eq!(r.omega(), 1.0);
        // Young's relation: a first estimate from a fast transient (λ = 0.5) is
        // corrected by the rate μ observed at that ω for the true λ = 0.9
        let mut r = Relax::new();
        r.observe(1.0);
        let e = feed(&mut r, 1.0, 0.5, 2);
        let w = r.omega();
        assert!((w - 2.0 / (1.0 + 0.5f64.sqrt())).abs() < 1e-12);
        let (lam, q) = (0.9, w - 1.0);
        let bq = 2.0 * q - w * w * lam;
        let mu = (-bq + (bq * bq - 4.0 * q * q).sqrt()) / 2.0;
        feed(&mut r, e, mu, 2);
        assert!((r.omega() - 2.0 / (1.0 + 0.1f64.sqrt())).abs() < 1e-9);
        // a very slow rate gives the cap, which then stays
        let mut r = Relax::new();
        let e = feed(&mut r, 1.0, 0.999_99, 3);
        assert_eq!(r.omega(), OMEGA_MAX);
        feed(&mut r, e, 0.98, 3);
        assert_eq!(r.omega(), OMEGA_MAX);
        // a rate that is not below one is no estimate
        let mut r = Relax::new();
        feed(&mut r, 1.0, 1.0, 4);
        assert_eq!(r.omega(), 1.0);
        // erratic ratios (increase, NaN) keep plain steps
        let mut r = Relax::new();
        for &x in &[1.0, 2.0, 0.5, 0.9, f64::NAN, 0.1] {
            r.observe(x);
        }
        assert_eq!(r.omega(), 1.0);
    }
}
