//! wasm-bindgen surface for `ot-core`.
//!
//! Conventions (mirroring `tda-wasm`): flat `Float64Array` in, flat
//! `Float64Array` out, row-major matrices. Every function validates its input
//! and throws a JS `Error` carrying the `OtError` message rather than trapping.
//! The logic lives in [`api`] (natively testable); this file only adapts types.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]

pub mod api;

use wasm_bindgen::prelude::*;

fn err(e: ot_core::OtError) -> JsValue {
    JsValue::from(js_sys::Error::new(&e.to_string()))
}

/// Crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Dense pairwise cost matrix (n×m, row-major). `metric`: 0 = squared
/// Euclidean, 1 = Euclidean, 2 = Minkowski-p (`|x−y|_p^p`).
#[wasm_bindgen]
pub fn pairwise_cost(
    x: &[f64],
    y: &[f64],
    d: usize,
    metric: u32,
    p: f64,
) -> Result<Vec<f64>, JsValue> {
    api::pairwise_cost(x, y, d, metric, p).map_err(err)
}

/// Result of an entropic OT solve.
#[wasm_bindgen]
pub struct SinkhornOutput {
    inner: ot_core::sinkhorn::SinkhornResult,
}

#[wasm_bindgen]
impl SinkhornOutput {
    /// Source potential (length n).
    #[wasm_bindgen(getter)]
    pub fn f(&self) -> Vec<f64> {
        self.inner.f.clone()
    }
    /// Target potential (length m).
    #[wasm_bindgen(getter)]
    pub fn g(&self) -> Vec<f64> {
        self.inner.g.clone()
    }
    /// `⟨P, C⟩`.
    #[wasm_bindgen(getter, js_name = transportCost)]
    pub fn transport_cost(&self) -> f64 {
        self.inner.transport_cost
    }
    /// `⟨f, a⟩ + ⟨g, b⟩`.
    #[wasm_bindgen(getter, js_name = dualValue)]
    pub fn dual_value(&self) -> f64 {
        self.inner.dual_value
    }
    /// L¹ marginal violation.
    #[wasm_bindgen(getter, js_name = marginalError)]
    pub fn marginal_error(&self) -> f64 {
        self.inner.marginal_error
    }
    /// Sweeps performed.
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> usize {
        self.inner.iterations
    }
    /// Converged flag.
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.inner.converged
    }
}

/// Entropic OT (log-domain Sinkhorn with ε-scaling). `cost` is n×m row-major.
/// `epsilon_scaling` ≤ 0 disables scaling; `method` 0 = log (stabilised, over-relaxed),
/// 1 = dense, 2 = log without over-relaxation.
#[wasm_bindgen]
pub fn sinkhorn_solve(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
    method: u32,
) -> Result<SinkhornOutput, JsValue> {
    api::sinkhorn_solve(a, b, cost, reg, max_iter, tol, epsilon_scaling, method)
        .map(|inner| SinkhornOutput { inner })
        .map_err(err)
}

/// Dense plan `P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)` from potentials.
#[wasm_bindgen]
pub fn sinkhorn_plan(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    f: &[f64],
    g: &[f64],
    reg: f64,
) -> Result<Vec<f64>, JsValue> {
    api::sinkhorn_plan(a, b, cost, f, g, reg).map_err(err)
}

/// Sinkhorn divergence from the three cost matrices. Returns
/// `[S, OT_xy, OT_xx, OT_yy]` (transport-cost form).
#[wasm_bindgen]
pub fn sinkhorn_divergence_solve(
    a: &[f64],
    b: &[f64],
    c_xy: &[f64],
    c_xx: &[f64],
    c_yy: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
) -> Result<Vec<f64>, JsValue> {
    api::sinkhorn_divergence_solve(a, b, c_xy, c_xx, c_yy, reg, max_iter, tol, epsilon_scaling)
        .map_err(err)
}

/// Exact OT output.
#[wasm_bindgen]
pub struct EmdOutput {
    inner: ot_core::emd::EmdResult,
}

#[wasm_bindgen]
impl EmdOutput {
    /// Dense optimal plan (n×m).
    #[wasm_bindgen(getter)]
    pub fn plan(&self) -> Vec<f64> {
        self.inner.plan.clone()
    }
    /// Optimal cost.
    #[wasm_bindgen(getter)]
    pub fn cost(&self) -> f64 {
        self.inner.cost
    }
    /// Source dual potential.
    #[wasm_bindgen(getter)]
    pub fn u(&self) -> Vec<f64> {
        self.inner.u.clone()
    }
    /// Target dual potential.
    #[wasm_bindgen(getter)]
    pub fn v(&self) -> Vec<f64> {
        self.inner.v.clone()
    }
    /// Simplex pivots performed.
    #[wasm_bindgen(getter)]
    pub fn pivots(&self) -> usize {
        self.inner.pivots
    }
}

/// Exact OT by network simplex. `max_pivots` 0 = automatic.
#[wasm_bindgen]
pub fn emd_solve(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    max_pivots: usize,
) -> Result<EmdOutput, JsValue> {
    api::emd_solve(a, b, cost, max_pivots)
        .map(|inner| EmdOutput { inner })
        .map_err(err)
}

/// Verify an exact solution by LP duality (the rule of
/// `ot_core::emd::verify`). Returns an empty string when the certificate
/// holds, else the first violated condition.
#[wasm_bindgen]
pub fn emd_verify(a: &[f64], b: &[f64], cost: &[f64], r: &EmdOutput, tol: f64) -> String {
    ot_core::emd::verify(a, b, cost, &r.inner, tol)
        .err()
        .unwrap_or_default()
}

/// `W_p^p` on the line (weights normalised internally).
#[wasm_bindgen]
pub fn wasserstein_1d_solve(
    x: &[f64],
    y: &[f64],
    a: &[f64],
    b: &[f64],
    p: f64,
) -> Result<f64, JsValue> {
    api::wasserstein_1d_solve(x, y, a, b, p).map_err(err)
}

/// Sliced Wasserstein distance with caller-supplied unit directions (`l × d`).
#[wasm_bindgen]
pub fn sliced_wasserstein_solve(
    x: &[f64],
    y: &[f64],
    d: usize,
    a: &[f64],
    b: &[f64],
    projections: &[f64],
    p: f64,
) -> Result<f64, JsValue> {
    api::sliced_wasserstein_solve(x, y, d, a, b, projections, p).map_err(err)
}

/// Unbalanced entropic OT. Returns `[transport_cost, mass, iterations, converged, f..., g...]`.
#[wasm_bindgen]
pub fn unbalanced_solve(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    reg: f64,
    reg_m: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
) -> Result<Vec<f64>, JsValue> {
    api::unbalanced_solve(a, b, cost, reg, reg_m, max_iter, tol, epsilon_scaling).map_err(err)
}

/// Fixed-support entropic barycenter. `hists` is `k × n` row-major.
#[wasm_bindgen]
pub fn barycenter_solve(
    hists: &[f64],
    n: usize,
    cost: &[f64],
    weights: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    debiased: bool,
) -> Result<Vec<f64>, JsValue> {
    api::barycenter_solve(hists, n, cost, weights, reg, max_iter, tol, debiased).map_err(err)
}

/// Entropic Gromov–Wasserstein (experimental). Returns `[gw_dist, iterations, converged, plan...]`.
#[wasm_bindgen]
pub fn gromov_solve(
    d1: &[f64],
    p: &[f64],
    d2: &[f64],
    q: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, JsValue> {
    api::gromov_solve(d1, p, d2, q, reg, max_iter, tol).map_err(err)
}

/// Exact Wasserstein distance `W_q` between persistence diagrams (flat
/// `[birth, death, ...]`, `±Infinity` for essential points) with ground
/// metric `L_p` (`internal_p` ≥ 1 or `Infinity`). Returns
/// `[distance, i0, j0, i1, j1, ...]`, `-1` standing for the diagonal.
#[wasm_bindgen]
pub fn persistence_wasserstein(
    dgm1: &[f64],
    dgm2: &[f64],
    order: f64,
    internal_p: f64,
) -> Result<Vec<f64>, JsValue> {
    api::persistence_wasserstein_solve(dgm1, dgm2, order, internal_p).map_err(err)
}

/// Exact bottleneck distance between persistence diagrams. Returns
/// `[distance, i0, j0, i1, j1, ...]`, `-1` standing for the diagonal.
#[wasm_bindgen]
pub fn persistence_bottleneck(dgm1: &[f64], dgm2: &[f64]) -> Result<Vec<f64>, JsValue> {
    api::persistence_bottleneck_solve(dgm1, dgm2).map_err(err)
}
