//! Entropic Gromov–Wasserstein (experimental).
//!
//! The Gromov–Wasserstein discrepancy [30](https://topolab.ai/ot/docs/references/#peyré-cuturi-and-solomon-2016)
//! is evaluated at the returned plan `P` as `Σ_{ijkl} (D_ik − D'_jl)² P_ij P_kl`.
//! With the square loss decomposition `L(a,b) = a² + b² − 2ab`, the gradient
//! tensor is
//!
//! ```text
//! (L ⊗ P)_ij = [D² p]_i + [D'² q]_j − 2 [D P D'ᵀ]_ij
//! ```
//!
//! costing two matrix products instead of `O(n²m²)`. Each outer step solves
//! entropic OT with cost `∇ = 2 (L ⊗ P)` (Sinkhorn, Cuturi 2013), starting from
//! `P⁰ = p qᵀ / Σp` (a coupling of `p` and `q` whatever their common mass) or
//! from [`EntropicGromovWassersteinOptions::initial_plan`]; the products are register-tiled ([`crate::linalg`]) and each
//! inner Sinkhorn is warm-started from the previous step's potentials and
//! runs to an L¹ marginal error of a tenth of the previous outer step, but
//! never below `tol` (nor below `1e-12`) and never above `1e-4`: an inner
//! solve far more accurate than the step it feeds only costs sweeps (6–36 %
//! of the time at n = 64–512), and once the plan has stopped moving a tenth
//! of a vanishing step would ask for a marginal error that Sinkhorn cannot
//! reach on a near-permutation plan, whose blocks exchange mass only
//! through near-zero entries. The result depends on the initialisation.
//! Convergence does not guarantee a local minimum.
//!
//! **Stopping.** `converged` requires an f64 outer step within `tol`, the
//! last inner Sinkhorn solve to have converged, and the returned plan's
//! marginals to be within that solve's tolerance (L¹), which is then `tol`
//! itself (kept within `[1e-12, 1e-4]`): a loose outer `tol` cannot hide an
//! inner solve that ran out of sweeps
//! ([`EntropicGromovWassersteinOptions::inner_max_iter`]). [`EntropicGromovWassersteinResult::change`] and
//! [`EntropicGromovWassersteinResult::marginal_error`] report the last step and the returned
//! plan's feasibility. The structures must be symmetric (the gradient formula
//! above assumes it). Twelve full plans are compared against POT's with
//! shared initial plans.
//!
//! **Mixed precision** ([`EntropicGromovWassersteinOptions::mixed_precision`], default). The
//! outer iteration is a contraction near its fixed point, so the gradient of
//! the early steps need not be exact: until the plan moves by less than
//! `1e-7` per step (`‖P_new − P‖_F`), the two `n³` products run in f32
//! (twice the SIMD lanes in wasm; relative error `√n · 2⁻²⁴` of the largest
//! entry, which alone would stall the step near 2e-8). Then the product
//! `D P D'ᵀ` is computed once in f64 and kept up to date with f32 products
//! of the plan's change, `D (P − P_prev) D'ᵀ`, added in f64: the change is
//! small, so the f32 error of each addition is `√n · 2⁻²⁴` of a small
//! quantity, and all of them together stay near `2⁻²⁴ √n Σ ‖P_t − P_{t−1}‖`
//! times `‖D‖ ‖D'‖`, far below what moves the plan by the tolerance. When the
//! step reaches the tolerance, or a phase stops reaching new minima for 50
//! steps, full f64 products take over, and only an f64 step ends the
//! iteration, so the result is a fixed point of the exact iteration to the
//! tolerance. On the size-sweep inputs (n = 64 to 512, ε = 0.05, tol 3e-9
//! to 3e-10) the run takes one outer step more than the all-f64 run (the
//! closing f64 step), its plan is within 1.2e-7 in L1 of that run's (each is
//! within the tolerance of the fixed point, not of the other) and the
//! objective within 2e-10.

use crate::linalg::{matmul, matmul_f32_into, transpose};
use crate::sinkhorn::{scaling_plan_warm, Method, SinkhornOptions};
use crate::util::{check_balanced, check_cost, check_tolerance, check_weights};
use crate::OtError;

/// Options for entropic GW.
#[derive(Clone, Debug)]
pub struct EntropicGromovWassersteinOptions {
    /// Entropic regularisation ε for the inner Sinkhorn.
    pub reg: f64,
    /// Maximum outer iterations.
    pub max_iter: usize,
    /// Stop when `‖P_new − P‖_F ≤ tol` (and the plan is feasible, see the
    /// module notes).
    pub tol: f64,
    /// Inner Sinkhorn sweeps per outer step.
    pub inner_max_iter: usize,
    /// Optional initial coupling (n×m, row-major) with the marginals `p` and
    /// `q` (within `1e-10 · max(Σp, 1)`, L¹) and no negative entry; `None`
    /// starts from `p qᵀ / Σp`. Different starts may reach different
    /// stationary points.
    pub initial_plan: Option<Vec<f64>>,
    /// Compute the gradient products in f32 until the plan moves by less
    /// than 1e-7 per outer step, then update an f64 product with f32
    /// products of the plan's change, and finish with f64 products (see the
    /// module notes). Same fixed point.
    /// Default `true`.
    pub mixed_precision: bool,
}

impl Default for EntropicGromovWassersteinOptions {
    fn default() -> Self {
        Self {
            reg: 0.05,
            max_iter: 1000,
            tol: 1e-9,
            inner_max_iter: 1000,
            mixed_precision: true,
            initial_plan: None,
        }
    }
}

/// Result of entropic GW.
#[derive(Clone, Debug)]
pub struct EntropicGromovWassersteinResult {
    /// Coupling `P` (n×m).
    pub plan: Vec<f64>,
    /// Gromov–Wasserstein discrepancy `Σ (D_ik − D'_jl)² P_ij P_kl` at
    /// the returned entropic plan, without a square root or a factor of ½.
    pub gw_discrepancy: f64,
    /// Outer iterations.
    pub iterations: usize,
    /// Whether the outer step met `tol` with a converged inner solve and a
    /// feasible plan (see the module notes).
    pub converged: bool,
    /// `‖P_new − P‖_F` of the last outer step; `∞` when none ran.
    pub change: f64,
    /// Largest L¹ error of the returned plan's row and column marginals.
    pub marginal_error: f64,
}

/// Entropic GW between metric-measure spaces `(D, p)` (n×n) and `(D', q)` (m×m).
/// Structure matrices C₁ and C₂ carry weights p and q respectively. TS and Python take (C1, C2, a, b) with a = p and b = q. Rust takes (d1, p, d2, q).
pub fn entropic_gromov_wasserstein(
    d1: &[f64],
    p: &[f64],
    d2: &[f64],
    q: &[f64],
    opts: &EntropicGromovWassersteinOptions,
) -> Result<EntropicGromovWassersteinResult, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(11);
    let n = p.len();
    let m = q.len();
    let sp = check_weights(p, "p")?;
    let sq = check_weights(q, "q")?;
    check_balanced(sp, sq)?;
    check_structure(d1, n, "d1")?;
    check_structure(d2, m, "d2")?;
    crate::kernel::check_reg(opts.reg)?;
    check_tolerance(opts.tol)?;
    // Constant part: [D² p]_i + [D'² q]_j
    let mut const_c = memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64);
    let mut d1sq_p = memory_phase::capacity_repeat!(0.0, n, (n) as u64);
    for i in 0..n {
        let mut s = 0.0;
        for k in 0..n {
            s += d1[i * n + k] * d1[i * n + k] * p[k];
        }
        d1sq_p[i] = s;
    }
    let mut d2sq_q = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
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
    // D² p and D'² q overflow before the gradient does
    finite_gradient(&const_c)?;
    let d2t = transpose(d2, m, m);
    let mut plan: Vec<f64> = match &opts.initial_plan {
        None => memory_phase::capacity_collect!((0..n * m).map(|e| (p[e / m] / sp) * q[e % m])),
        Some(initial) => {
            if initial.len() as u64 != crate::util::matrix_len(n, m) {
                return Err(OtError::Shape {
                    expected: crate::util::matrix_len(n, m),
                    got: initial.len(),
                    what: "initial_plan",
                });
            }
            if let Some(e) = initial.iter().position(|&x| !(x >= 0.0 && x.is_finite())) {
                return Err(OtError::InvalidEntry {
                    what: "initial_plan",
                    index: e as u64,
                    value: initial[e],
                    valid: "finite and non-negative",
                });
            }
            let err = marginal_error(initial, p, q);
            if !(err <= 1e-10 * sp.max(1.0)) {
                return Err(OtError::InvalidParameter {
                    name: "the marginal error of initial_plan",
                    value: err,
                    valid: "at most 1e-10 times the larger of the total mass and 1 \
                            (a coupling of the two weight vectors)",
                });
            }
            initial.clone()
        }
    };
    let mut tens = memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64);
    let mut sk_opts = SinkhornOptions {
        reg: opts.reg,
        max_iter: opts.inner_max_iter,
        tol: 1e-4,
        method: Method::SinkhornStabilized,
        epsilon_scaling: None,
        check_every: 10,
        overrelaxation: true,
    };
    // Each inner solve starts from the previous one's potentials: the
    // gradient moves little between outer steps, so this saves most sweeps
    // and lands on the same fixed point (to the inner tolerance).
    let (mut fp, mut gp) = (
        memory_phase::capacity_repeat!(0.0, n, (n) as u64),
        memory_phase::capacity_repeat!(0.0, m, (m) as u64),
    );
    // After the swap this holds the previous plan. The increment phase
    // uses it to take a difference, the other products can use it as
    // scratch. The inner solver then overwrites every entry.
    let mut new_plan = memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64);
    let mut iters = 0;
    let mut converged = false;
    // f32 products while the plan still moves by more than `F32_SWITCH` per
    // outer step, f64 from then on (see the module notes).
    let mut lo = opts.mixed_precision.then(|| Lo32::new(d1, &d2t, n, m));
    let mut phase = Precision::new(opts.mixed_precision);
    let mut last_step = f64::INFINITY;
    for _ in 0..opts.max_iter {
        match phase.now {
            Phase::F32 => lo
                .as_mut()
                .unwrap()
                .gradient_tensor(&plan, &const_c, &mut tens),
            Phase::Increment => {
                lo.as_mut()
                    .unwrap()
                    .increment(d1, &d2t, &plan, &const_c, &mut new_plan, &mut tens)
            }
            Phase::F64 => {
                gradient_tensor(d1, &d2t, &plan, &const_c, n, m, &mut new_plan, &mut tens)
            }
        }
        finite_gradient(&tens)?;
        // the inner solve to a tenth of the last outer step, but not below
        // `tol`: a step far within `tol` must not demand a plan more feasible
        // than `tol` (1e-12 at least, for `tol = 0`; 1e-4 at most)
        sk_opts.tol = inner_tol(last_step, opts.tol);
        let (_, inner_converged) =
            scaling_plan_warm(p, q, &tens, &sk_opts, &mut fp, &mut gp, &mut new_plan);
        let mut delta = 0.0;
        for e in 0..n * m {
            let d = new_plan[e] - plan[e];
            delta += d * d;
        }
        std::mem::swap(&mut plan, &mut new_plan);
        iters += 1;
        last_step = delta.sqrt();
        // only an f64 step within `tol` ends the iteration, and only with a
        // converged inner solve whose plan is feasible to its tolerance
        if phase.observe(delta.sqrt(), opts.tol)
            && inner_converged
            && marginal_error(&plan, p, q) <= sk_opts.tol
        {
            converged = true;
            break;
        }
    }
    let gw = square_loss(d1, d2, &plan, m, &mut new_plan, &mut d1sq_p, &mut d2sq_q);
    if !gw.is_finite() {
        return Err(OtError::Unrepresentable(
            "the Gromov–Wasserstein cost overflows: rescale the structure matrices",
        ));
    }
    let marginal_error = marginal_error(&plan, p, q);
    Ok(EntropicGromovWassersteinResult {
        plan,
        gw_discrepancy: gw,
        iterations: iters,
        converged,
        change: last_step,
        marginal_error,
    })
}

/// Evaluate the returned plan, whose marginals can differ from the requested
/// ones. For each row k and target j, centre `D'[j,l]` at its mean under `P[k,:]`.
/// The inner sum over l is `mass * (D[i,k] - mean)^2 + weighted variance`.
/// This keeps all terms nonnegative even near an isometry, in O(nm(n+m)).
fn square_loss(
    d1: &[f64],
    d2: &[f64],
    plan: &[f64],
    m: usize,
    transposed: &mut [f64],
    column: &mut [f64],
    weights: &mut [f64],
) -> f64 {
    let n = plan.len() / m;
    // Read both factors contiguously in the innermost sum. A structure
    // matrix can be symmetric only up to tolerance, so copy the column.
    for (i, row) in plan.chunks_exact(m).enumerate() {
        for (j, &v) in row.iter().enumerate() {
            transposed[j * n + i] = v;
        }
    }
    let mut cost = 0.;
    for (k, row) in plan.chunks_exact(m).enumerate() {
        let mass: f64 = row.iter().sum();
        if mass == 0. {
            continue;
        }
        for (w, &v) in weights.iter_mut().zip(row) {
            *w = v / mass;
        }
        for (v, r) in column.iter_mut().zip(d1.chunks_exact(n)) {
            *v = r[k];
        }
        for (col, distances) in transposed.chunks_exact(n).zip(d2.chunks_exact(m)) {
            let mean: f64 = weights.iter().zip(distances).map(|(w, d)| w * d).sum();
            let variance: f64 = row
                .iter()
                .zip(distances)
                .map(|(w, d)| w * (d - mean).powi(2))
                .sum();
            for (&p, &d) in col.iter().zip(column.iter()) {
                cost += p * (mass * (d - mean).powi(2) + variance);
            }
        }
    }
    cost
}

/// L¹ tolerance of the inner solve after an outer step of `step`: a tenth
/// of the step, at least `tol` and `1e-12`, at most `1e-4`.
fn inner_tol(step: f64, tol: f64) -> f64 {
    (0.1 * step).max(tol).clamp(1e-12, 1e-4)
}

/// `max(‖P1 − p‖₁, ‖Pᵀ1 − q‖₁)`, `∞` if `P` has a non-finite entry.
/// The gradient (or its constant part) must be finite (`check_cost`'s
/// vectorised scan).
fn finite_gradient(g: &[f64]) -> Result<(), OtError> {
    check_cost(g, 1, g.len()).map_err(|_| {
        OtError::Unrepresentable(
            "the gradient of the objective overflows: rescale the structure matrices",
        )
    })
}

/// A structure matrix (`size × size`, row-major) must have that shape,
/// finite entries and be symmetric (within a relative 1e-12): the gradient
/// is that of the square loss for symmetric matrices.
fn check_structure(d: &[f64], size: usize, what: &'static str) -> Result<(), OtError> {
    let expected = crate::util::matrix_len(size, size);
    if d.len() as u64 != expected {
        return Err(OtError::Shape {
            expected,
            got: d.len(),
            what,
        });
    }
    if let Some(e) = d.iter().position(|x| !x.is_finite()) {
        return Err(OtError::InvalidEntry {
            what,
            index: e as u64,
            value: d[e],
            valid: "finite",
        });
    }
    for i in 0..size {
        for j in 0..i {
            let (x, y) = (d[i * size + j], d[j * size + i]);
            if (x - y).abs() > 1e-12 * x.abs().max(y.abs()).max(1.0) {
                return Err(OtError::InvalidEntry {
                    what,
                    index: (i * size + j) as u64,
                    value: x,
                    valid:
                        "equal to the entry at the transposed position, within a relative 1e-12 \
                            (the structure matrices must be symmetric)",
                });
            }
        }
    }
    Ok(())
}

fn marginal_error(plan: &[f64], p: &[f64], q: &[f64]) -> f64 {
    let m = q.len();
    if !plan.iter().all(|x| x.is_finite()) {
        return f64::INFINITY;
    }
    let mut cols = memory_phase::capacity_repeat!(0.0, m, (m) as u64);
    let mut rows = 0.0;
    for (row, &pi) in plan.chunks_exact(m).zip(p) {
        let mut s = 0.0;
        for (c, &x) in cols.iter_mut().zip(row) {
            s += x;
            *c += x;
        }
        rows += (s - pi).abs();
    }
    let cols: f64 = cols.iter().zip(q).map(|(c, qj)| (c - qj).abs()).sum();
    rows.max(cols)
}

/// Below this outer step `‖P_new − P‖_F` the f32 products of the whole
/// plan give way to f32 products of its change (see the module notes). f32
/// products alone stall the outer step near 2e-8 (measured with the GPU
/// product).
const F32_SWITCH: f64 = 1e-7;

/// How the next gradient is computed.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// f32 products of the whole plan.
    F32,
    /// The f64 product `D P D'ᵀ` updated with f32 products of the plan's change.
    Increment,
    /// f64 products of the whole plan.
    F64,
}

/// The phase of the next outer step.
struct Precision {
    now: Phase,
    best: f64,
    since_best: usize,
}

impl Precision {
    fn new(mixed: bool) -> Self {
        Self {
            now: if mixed { Phase::F32 } else { Phase::F64 },
            best: f64::INFINITY,
            since_best: 0,
        }
    }

    /// Record an outer step `‖P_new − P‖_F`; `true` when it ends the
    /// iteration (an f64 step within `tol`). The f32 phase ends at
    /// `F32_SWITCH`, the increment phase at `tol`, either one after 50 steps
    /// without a new minimum (its rounding then dominates the step).
    fn observe(&mut self, step: f64, tol: f64) -> bool {
        if self.now == Phase::F64 {
            return step <= tol;
        }
        if step < self.best {
            self.best = step;
            self.since_best = 0;
        } else {
            self.since_best += 1;
        }
        let end = if self.now == Phase::F32 {
            F32_SWITCH.max(tol)
        } else {
            tol
        };
        if step <= end || self.since_best >= 50 {
            self.now = if self.now == Phase::F32 {
                Phase::Increment
            } else {
                Phase::F64
            };
            (self.best, self.since_best) = (f64::INFINITY, 0);
        }
        false
    }
}

/// The f32 copies and scratch of the mixed-precision phases.
struct Lo32 {
    d1: Vec<f32>,
    d2t: Vec<f32>,
    plan: Vec<f32>,
    tmp: Vec<f32>,
    tens: Vec<f32>,
    n: usize,
    m: usize,
    /// Increment phase: `D P D'ᵀ` at the previous plan (empty before).
    base: Vec<f64>,
}

impl Lo32 {
    fn new(d1: &[f64], d2t: &[f64], n: usize, m: usize) -> Self {
        let f32s = |v: &[f64]| memory_phase::capacity_collect!(v.iter().map(|&x| x as f32));
        Self {
            d1: f32s(d1),
            d2t: f32s(d2t),
            plan: memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64),
            tmp: memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64),
            tens: memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64),
            n,
            m,
            base: Vec::new(),
        }
    }

    /// The gradient from `D P D'ᵀ` updated by the f32 product of the plan's
    /// change since the last call (computed in f64 on the first call).
    fn increment(
        &mut self,
        d1: &[f64],
        d2t: &[f64],
        plan: &[f64],
        const_c: &[f64],
        tmp: &mut [f64],
        tens: &mut [f64],
    ) {
        let (n, m) = (self.n, self.m);
        if self.base.is_empty() {
            self.base = memory_phase::capacity_repeat!(0.0, n * m, (n) as u64 * (m) as u64);
            matmul(d1, plan, tmp, n, n, m);
            matmul(tmp, d2t, &mut self.base, n, m, m);
        } else {
            for ((x, &y), &z) in self.plan.iter_mut().zip(plan).zip(tmp.iter()) {
                *x = (y - z) as f32;
            }
            matmul_f32_into(&self.d1, &self.plan, &mut self.tmp, n, n, m);
            matmul_f32_into(&self.tmp, &self.d2t, &mut self.tens, n, m, m);
            for (b, &x) in self.base.iter_mut().zip(&self.tens) {
                *b += x as f64;
            }
        }
        for ((t, &c), &b) in tens.iter_mut().zip(const_c).zip(&self.base) {
            *t = 2.0 * (c - 2.0 * b);
        }
    }

    /// [`gradient_tensor`] with f32 products (the constant part stays f64).
    fn gradient_tensor(&mut self, plan: &[f64], const_c: &[f64], tens: &mut [f64]) {
        let (n, m) = (self.n, self.m);
        for (x, &y) in self.plan.iter_mut().zip(plan) {
            *x = y as f32;
        }
        matmul_f32_into(&self.d1, &self.plan, &mut self.tmp, n, n, m);
        matmul_f32_into(&self.tmp, &self.d2t, &mut self.tens, n, m, m);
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
    fn a_nonfinite_coupling_has_infinite_marginal_error() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let plan = [0.5, 0., value, 0.5];
            assert_eq!(marginal_error(&plan, &[0.5; 2], &[0.5; 2]), f64::INFINITY);
        }
    }

    #[test]
    fn centred_loss_reads_the_original_columns_and_skips_zero_mass() {
        let d1 = [0., 1., 2., 1. + 1e-12, 0., 3., 2., 3., 0.];
        let d2 = [0., 0.5, 0.5, 0.];
        let plan = [0.25, 0.125, 0., 0., 0.5, 0.125];
        let mut reference = 0.;
        for k in 0..3 {
            for j in 0..2 {
                for i in 0..3 {
                    for l in 0..2 {
                        let d: f64 = d1[i * 3 + k] - d2[j * 2 + l];
                        reference += plan[i * 2 + j] * plan[k * 2 + l] * d * d;
                    }
                }
            }
        }
        let actual = square_loss(
            &d1,
            &d2,
            &plan,
            2,
            &mut [f64::NAN; 6],
            &mut [f64::NAN; 3],
            &mut [f64::NAN; 2],
        );
        assert!((actual - reference).abs() < 1e-14);
    }

    #[test]
    fn precision_switches_on_a_small_or_stalled_step() {
        let tol = 1e-9;
        let mut s = Precision::new(true);
        assert!(!s.observe(1e-3, tol) && !s.observe(2e-3, tol));
        assert_eq!(s.now, Phase::F32);
        // only an f64 step ends the iteration, however small the others are
        assert!(!s.observe(F32_SWITCH, tol));
        assert_eq!(s.now, Phase::Increment);
        assert!(!s.observe(1e-8, tol) && !s.observe(tol, tol));
        assert_eq!(s.now, Phase::F64);
        assert!(!s.observe(2.0 * tol, tol) && s.observe(tol, tol));
        // a tolerance above the f32 switch ends the f32 phase there
        let mut s = Precision::new(true);
        assert!(!s.observe(1e-6, 1e-5));
        assert_eq!(s.now, Phase::Increment);
        // 50 steps without a new minimum end a phase
        let mut s = Precision::new(true);
        for phase in [Phase::F32, Phase::Increment] {
            s.observe(1e-3, tol);
            for _ in 0..49 {
                s.observe(1e-3, tol);
            }
            assert_eq!(s.now, phase);
            s.observe(1e-3, tol);
        }
        assert_eq!(s.now, Phase::F64, "50 steps without a new minimum");
        assert_eq!(Precision::new(false).now, Phase::F64);
    }

    #[test]
    fn inner_tolerance_is_a_tenth_of_the_step_but_not_below_tol() {
        assert_eq!(inner_tol(f64::INFINITY, 1e-9), 1e-4);
        assert_eq!(inner_tol(1e-6, 1e-9), 0.1 * 1e-6);
        // a step within tol asks for a plan feasible to tol, not to step / 10
        assert_eq!(inner_tol(1e-10, 1e-9), 1e-9);
        assert_eq!(inner_tol(0.0, 1e-9), 1e-9);
        assert_eq!(inner_tol(0.0, 0.0), 1e-12);
        assert_eq!(inner_tol(0.0, 1e-2), 1e-4);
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
        let opts = EntropicGromovWassersteinOptions {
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
            &EntropicGromovWassersteinOptions {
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
        assert!((mixed.gw_discrepancy - exact.gw_discrepancy).abs() < 1e-11);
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
            &EntropicGromovWassersteinOptions {
                reg: 0.01,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r.gw_discrepancy < 0.05, "gw={}", r.gw_discrepancy);
    }
}
