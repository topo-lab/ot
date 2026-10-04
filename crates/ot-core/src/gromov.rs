//! Entropic Gromov–Wasserstein (experimental).
//!
//! `GW² = min_{P ∈ Π(p,q)} Σ_{ijkl} (D_ik − D'_jl)² P_ij P_kl` (Mémoli 2011,
//! FoCM 11). Solved by the projected-gradient scheme of Peyré, Cuturi, Solomon
//! 2016 (*Gromov-Wasserstein averaging of kernel and distance matrices*, ICML):
//! with the square loss decomposition `L(a,b) = a² + b² − 2ab`, the gradient
//! tensor is (their Prop. 1)
//!
//! ```text
//! (L ⊗ P)_ij = [D² p]_i + [D'² q]_j − 2 [D P D'ᵀ]_ij
//! ```
//!
//! costing two matrix products instead of `O(n²m²)`. Each outer step solves
//! entropic OT with cost `∇ = 2 (L ⊗ P)` (Sinkhorn, Cuturi 2013), starting from
//! `P⁰ = p qᵀ`; the products are register-tiled ([`crate::linalg`]) and each
//! inner Sinkhorn is warm-started from the previous step's potentials. This is a non-convex problem: the result is a stationary point
//! that depends on the initialisation, and agreement with other implementations
//! is expected only up to that caveat.
//!
//! **Mixed precision** ([`GromovOptions::mixed_precision`], default). The
//! outer iteration is a contraction near its fixed point, so the gradient of
//! the early steps need not be exact: until the plan moves by less than
//! `1e-7` per step (`‖P_new − P‖_F`), the two `n³` products run in f32
//! (twice the SIMD lanes in wasm; relative error `√n · 2⁻²⁴` of the largest
//! entry, which alone would stall the step near 2e-8), then in f64 to the
//! tolerance. If the f32 steps stop reaching new minima for 50 steps, f64
//! takes over early. On the comparison inputs (n = 128, 256, ε = 0.05, tol
//! 1e-9 and 3e-10) the outer iteration counts are unchanged and the plan
//! moves by ≤ 3e-9 in L1 against the all-f64 run.

use crate::linalg::{matmul, matmul_f32, transpose};
use crate::sinkhorn::{scaling_plan_warm, Method, SinkhornOptions};
use crate::util::{check_cost, check_weights};
use crate::OtError;

/// Options for entropic GW.
#[derive(Clone, Debug)]
pub struct GromovOptions {
    /// Entropic regularisation ε for the inner Sinkhorn.
    pub reg: f64,
    /// Maximum outer iterations.
    pub max_iter: usize,
    /// Stop when `‖P_new − P‖_F ≤ tol`.
    pub tol: f64,
    /// Inner Sinkhorn sweeps per outer step.
    pub inner_max_iter: usize,
    /// Compute the gradient products in f32 until the plan moves by less
    /// than 1e-7 per outer step, then in f64 (see the module notes). Same
    /// fixed point; about 1.3× faster in wasm. Default `true`.
    pub mixed_precision: bool,
}

impl Default for GromovOptions {
    fn default() -> Self {
        Self {
            reg: 0.05,
            max_iter: 1000,
            tol: 1e-9,
            inner_max_iter: 1000,
            mixed_precision: true,
        }
    }
}

/// Result of entropic GW.
#[derive(Clone, Debug)]
pub struct GromovResult {
    /// Coupling `P` (n×m).
    pub plan: Vec<f64>,
    /// GW objective `Σ (D_ik − D'_jl)² P_ij P_kl` at the returned plan.
    pub gw_dist: f64,
    /// Outer iterations.
    pub iterations: usize,
    /// Converged flag.
    pub converged: bool,
}

/// Entropic GW between metric-measure spaces `(D, p)` (n×n) and `(D', q)` (m×m).
pub fn entropic_gromov_wasserstein(
    d1: &[f64],
    p: &[f64],
    d2: &[f64],
    q: &[f64],
    opts: &GromovOptions,
) -> Result<GromovResult, OtError> {
    let n = p.len();
    let m = q.len();
    let sp = check_weights(p, "p")?;
    let sq = check_weights(q, "q")?;
    crate::util::check_balanced(sp, sq)?;
    check_cost(d1, n, n)?;
    check_cost(d2, m, m)?;
    if !(opts.reg > 0.0) {
        return Err(OtError::InvalidParameter("reg", opts.reg));
    }
    // Constant part: [D² p]_i + [D'² q]_j
    let mut const_c = vec![0.0; n * m];
    let mut d1sq_p = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for k in 0..n {
            s += d1[i * n + k] * d1[i * n + k] * p[k];
        }
        d1sq_p[i] = s;
    }
    let mut d2sq_q = vec![0.0; m];
    for j in 0..m {
        let mut s = 0.0;
        for l in 0..m {
            s += d2[j * m + l] * d2[j * m + l] * q[l];
        }
        d2sq_q[j] = s;
    }
    for i in 0..n {
        for j in 0..m {
            const_c[i * m + j] = d1sq_p[i] + d2sq_q[j];
        }
    }
    let d2t = transpose(d2, m, m);
    let mut plan: Vec<f64> = (0..n * m).map(|e| p[e / m] * q[e % m]).collect();
    let mut tens = vec![0.0; n * m];
    let mut tmp = vec![0.0; n * m]; // D P
    let sk_opts = SinkhornOptions {
        reg: opts.reg,
        max_iter: opts.inner_max_iter,
        tol: 1e-12,
        method: Method::Log,
        epsilon_scaling: None,
        check_every: 10,
        overrelaxation: true,
    };
    // Each inner solve starts from the previous one's potentials: the
    // gradient moves little between outer steps, so this saves most sweeps
    // and lands on the same fixed point (to the inner tolerance).
    let (mut fp, mut gp) = (vec![0.0; n], vec![0.0; m]);
    let mut new_plan = vec![0.0; n * m];
    let mut iters = 0;
    let mut converged = false;
    // f32 products while the plan still moves by more than `F32_SWITCH` per
    // outer step, f64 from then on (see the module notes).
    let mut lo = Lo32::new(d1, &d2t, n, m);
    let mut phase = Precision::new(opts.mixed_precision);
    for _ in 0..opts.max_iter {
        if phase.f32 {
            lo.gradient_tensor(&plan, &const_c, &mut tens);
        } else {
            gradient_tensor(d1, &d2t, &plan, &const_c, n, m, &mut tmp, &mut tens);
        }
        check_cost(&tens, n, m)?;
        scaling_plan_warm(p, q, &tens, &sk_opts, &mut fp, &mut gp, &mut new_plan);
        let mut delta = 0.0;
        for e in 0..n * m {
            let d = new_plan[e] - plan[e];
            delta += d * d;
        }
        std::mem::swap(&mut plan, &mut new_plan);
        iters += 1;
        if delta.sqrt() <= opts.tol {
            converged = true;
            break;
        }
        phase.observe(delta.sqrt());
    }
    gradient_tensor(d1, &d2t, &plan, &const_c, n, m, &mut tmp, &mut tens);
    // ⟨L ⊗ P, P⟩ = Σ_ijkl L(D_ik, D'_jl) P_ij P_kl  (tens holds the gradient 2·L⊗P)
    let gw: f64 = 0.5 * tens.iter().zip(&plan).map(|(t, pp)| t * pp).sum::<f64>();
    Ok(GromovResult {
        plan,
        gw_dist: gw,
        iterations: iters,
        converged,
    })
}

/// Below this outer step `‖P_new − P‖_F` the gradient products switch from
/// f32 to f64 (see the module notes). f32 products alone stall the outer
/// step near 2e-8 (measured with the GPU product, `CHANGELOG.md`).
const F32_SWITCH: f64 = 1e-7;

/// Which precision the next gradient products use.
struct Precision {
    f32: bool,
    best: f64,
    since_best: usize,
}

impl Precision {
    fn new(mixed: bool) -> Self {
        Self {
            f32: mixed,
            best: f64::INFINITY,
            since_best: 0,
        }
    }

    /// Record an outer step `‖P_new − P‖_F`: f64 from here on once it is
    /// below `F32_SWITCH`, or once it has not reached a new minimum for 50
    /// steps (f32 rounding then dominates it).
    fn observe(&mut self, step: f64) {
        if step < self.best {
            self.best = step;
            self.since_best = 0;
        } else {
            self.since_best += 1;
        }
        if step <= F32_SWITCH || self.since_best >= 50 {
            self.f32 = false;
        }
    }
}

/// The f32 copies and scratch of the early outer steps.
struct Lo32 {
    d1: Vec<f32>,
    d2t: Vec<f32>,
    plan: Vec<f32>,
    tmp: Vec<f32>,
    tens: Vec<f32>,
    n: usize,
    m: usize,
}

impl Lo32 {
    fn new(d1: &[f64], d2t: &[f64], n: usize, m: usize) -> Self {
        let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        Self {
            d1: f32s(d1),
            d2t: f32s(d2t),
            plan: vec![0.0; n * m],
            tmp: vec![0.0; n * m],
            tens: vec![0.0; n * m],
            n,
            m,
        }
    }

    /// [`gradient_tensor`] with f32 products (the constant part stays f64).
    fn gradient_tensor(&mut self, plan: &[f64], const_c: &[f64], tens: &mut [f64]) {
        let (n, m) = (self.n, self.m);
        for (x, &y) in self.plan.iter_mut().zip(plan) {
            *x = y as f32;
        }
        matmul_f32(&self.d1, &self.plan, &mut self.tmp, n, n, m);
        matmul_f32(&self.tmp, &self.d2t, &mut self.tens, n, m, m);
        for ((t, &c), &x) in tens.iter_mut().zip(const_c).zip(&self.tens) {
            *t = 2.0 * (c - 2.0 * x as f64);
        }
    }
}

/// `tens = 2 · (const_c − 2 · D P D'ᵀ)`: the gradient of the quadratic
/// objective `⟨L ⊗ P, P⟩` (the factor 2 matters for how ε is interpreted; it
/// matches POT's `gwggrad`). `d2t` is `D'ᵀ`; both products are register-tiled
/// ([`crate::linalg::matmul`]) and sum in the same order as the naive loops.
#[allow(clippy::too_many_arguments)]
fn gradient_tensor(
    d1: &[f64],
    d2t: &[f64],
    plan: &[f64],
    const_c: &[f64],
    n: usize,
    m: usize,
    tmp: &mut [f64],
    tens: &mut [f64],
) {
    // tmp = D1 · P  (n×m)
    matmul(d1, plan, tmp, n, n, m);
    // tens = D1 P D2ᵀ, then 2 (const − 2 · tens) in place
    matmul(tmp, d2t, tens, n, m, m);
    for (t, &c) in tens.iter_mut().zip(const_c) {
        *t = 2.0 * (c - 2.0 * *t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost::{pairwise, Metric};

    #[test]
    fn precision_switches_on_a_small_or_stalled_step() {
        let mut s = Precision::new(true);
        s.observe(1e-3);
        s.observe(2e-3);
        assert!(s.f32);
        s.observe(F32_SWITCH);
        assert!(!s.f32);
        let mut s = Precision::new(true);
        s.observe(1e-3);
        for _ in 0..49 {
            s.observe(1e-3);
        }
        assert!(s.f32);
        s.observe(1e-3);
        assert!(!s.f32, "50 steps without a new minimum");
        assert!(!Precision::new(false).f32);
    }

    #[test]
    fn mixed_precision_reaches_the_all_f64_fixed_point() {
        // 40 + 50 points in the plane: f32 products for the early outer steps
        // must not change where the iteration ends up.
        let pts = |n: usize, s: f64| -> Vec<f64> {
            (0..2 * n)
                .map(|e| (e as f64 * s).sin() * 0.5 + 0.5)
                .collect()
        };
        let (x, y) = (pts(40, 0.71), pts(50, 1.37));
        let d1 = pairwise(&x, &x, 2, Metric::Euclidean).unwrap();
        let d2 = pairwise(&y, &y, 2, Metric::Euclidean).unwrap();
        let (p, q) = (vec![1.0 / 40.0; 40], vec![1.0 / 50.0; 50]);
        let opts = GromovOptions {
            reg: 0.02,
            tol: 1e-11,
            max_iter: 10_000,
            ..Default::default()
        };
        let mixed = entropic_gromov_wasserstein(&d1, &p, &d2, &q, &opts).unwrap();
        let exact = entropic_gromov_wasserstein(
            &d1,
            &p,
            &d2,
            &q,
            &GromovOptions {
                mixed_precision: false,
                ..opts.clone()
            },
        )
        .unwrap();
        assert!(mixed.converged && exact.converged);
        // both within the tolerance of one fixed point: L1 ≤ √(nm) · (Frobenius distance)
        let dp: f64 = mixed
            .plan
            .iter()
            .zip(&exact.plan)
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(dp < 1e-8, "plan L1 diff {dp}");
        assert!((mixed.gw_dist - exact.gw_dist).abs() < 1e-11);
    }

    #[test]
    fn isometric_copies_have_near_zero_gw() {
        // Asymmetric cloud vs a rotated+translated copy: GW ≈ 0 (up to entropic
        // blur). A symmetric shape such as a square is *not* a valid test: the
        // uniform coupling is then a fixed point of the projected-gradient
        // scheme (the same holds in POT).
        let x = [0.0, 0.0, 1.0, 0.1, 0.3, 0.9, 0.7, 0.4];
        let c = 0.6f64.cos();
        let s = 0.6f64.sin();
        let mut y = vec![0.0; 8];
        for i in 0..4 {
            y[2 * i] = c * x[2 * i] - s * x[2 * i + 1] + 3.0;
            y[2 * i + 1] = s * x[2 * i] + c * x[2 * i + 1] - 1.0;
        }
        let d1 = pairwise(&x, &x, 2, Metric::Euclidean).unwrap();
        let d2 = pairwise(&y, &y, 2, Metric::Euclidean).unwrap();
        let p = [0.25; 4];
        let r = entropic_gromov_wasserstein(
            &d1,
            &p,
            &d2,
            &p,
            &GromovOptions {
                reg: 0.01,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r.gw_dist < 0.05, "gw={}", r.gw_dist);
    }
}
