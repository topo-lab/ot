//! wasm-bindgen surface for `ot-core`.
//!
//! Conventions (mirroring `tda-wasm`): flat `Float64Array` in, flat
//! `Float64Array` out, row-major matrices, no handles to free. Every function
//! validates its input and throws a JS `Error` with the `OtError` message on
//! bad input rather than trapping.

#![forbid(unsafe_code)]

use ot_core::barycenter::{barycenter, BarycenterOptions};
use ot_core::cost::{pairwise, Metric};
use ot_core::emd::{emd, EmdOptions};
use ot_core::gromov::{entropic_gromov_wasserstein, GromovOptions};
use ot_core::one_d::{sliced_wasserstein, wasserstein_1d};
use ot_core::sinkhorn::{sinkhorn, sinkhorn_divergence, Method, SinkhornOptions};
use ot_core::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use wasm_bindgen::prelude::*;

fn err(e: ot_core::OtError) -> JsValue {
    JsValue::from(js_sys::Error::new(&e.to_string()))
}

fn metric_from(code: u32, p: f64) -> Metric {
    match code {
        1 => Metric::Euclidean,
        2 => Metric::MinkowskiP(p),
        _ => Metric::SqEuclidean,
    }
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
    pairwise(x, y, d, metric_from(metric, p)).map_err(err)
}

/// Result of an entropic OT solve, exposed to JS with getters.
#[wasm_bindgen]
pub struct SinkhornOutput {
    f: Vec<f64>,
    g: Vec<f64>,
    transport_cost: f64,
    dual_value: f64,
    marginal_error: f64,
    iterations: usize,
    converged: bool,
}

#[wasm_bindgen]
impl SinkhornOutput {
    /// Source potential (length n).
    #[wasm_bindgen(getter)]
    pub fn f(&self) -> Vec<f64> {
        self.f.clone()
    }
    /// Target potential (length m).
    #[wasm_bindgen(getter)]
    pub fn g(&self) -> Vec<f64> {
        self.g.clone()
    }
    /// `⟨P, C⟩`.
    #[wasm_bindgen(getter, js_name = transportCost)]
    pub fn transport_cost(&self) -> f64 {
        self.transport_cost
    }
    /// `⟨f, a⟩ + ⟨g, b⟩`.
    #[wasm_bindgen(getter, js_name = dualValue)]
    pub fn dual_value(&self) -> f64 {
        self.dual_value
    }
    /// L¹ marginal violation.
    #[wasm_bindgen(getter, js_name = marginalError)]
    pub fn marginal_error(&self) -> f64 {
        self.marginal_error
    }
    /// Sweeps performed.
    #[wasm_bindgen(getter)]
    pub fn iterations(&self) -> usize {
        self.iterations
    }
    /// Converged flag.
    #[wasm_bindgen(getter)]
    pub fn converged(&self) -> bool {
        self.converged
    }
}

/// Entropic OT (log-domain Sinkhorn with ε-scaling). `cost` is n×m row-major.
/// `epsilon_scaling` ≤ 0 disables scaling; `method` 0 = log, 1 = dense.
#[allow(clippy::too_many_arguments)]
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
    let opts = SinkhornOptions {
        reg,
        max_iter,
        tol,
        method: if method == 1 {
            Method::Dense
        } else {
            Method::Log
        },
        epsilon_scaling: if epsilon_scaling > 0.0 {
            Some(epsilon_scaling)
        } else {
            None
        },
        check_every: 10,
    };
    let r = sinkhorn(a, b, cost, &opts).map_err(err)?;
    Ok(SinkhornOutput {
        f: r.f,
        g: r.g,
        transport_cost: r.transport_cost,
        dual_value: r.dual_value,
        marginal_error: r.marginal_error,
        iterations: r.iterations,
        converged: r.converged,
    })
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
    let n = a.len();
    let m = b.len();
    if f.len() != n || g.len() != m || cost.len() != n * m {
        return Err(err(ot_core::OtError::Shape {
            expected: n * m,
            got: cost.len(),
            what: "cost/potentials",
        }));
    }
    let mut p = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            p[i * m + j] = a[i] * b[j] * ((f[i] + g[j] - cost[i * m + j]) / reg).exp();
        }
    }
    Ok(p)
}

/// Sinkhorn divergence `S_ε` from the three cost matrices. Returns
/// `[S, OT_xy, OT_xx, OT_yy]` (transport-cost form).
#[allow(clippy::too_many_arguments)]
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
    let opts = SinkhornOptions {
        reg,
        max_iter,
        tol,
        method: Method::Log,
        epsilon_scaling: if epsilon_scaling > 0.0 {
            Some(epsilon_scaling)
        } else {
            None
        },
        check_every: 10,
    };
    let (s, xy, xx, yy) = sinkhorn_divergence(a, b, c_xy, c_xx, c_yy, &opts).map_err(err)?;
    Ok(vec![s, xy, xx, yy])
}

/// Exact OT output.
#[wasm_bindgen]
pub struct EmdOutput {
    plan: Vec<f64>,
    cost: f64,
    u: Vec<f64>,
    v: Vec<f64>,
    pivots: usize,
}

#[wasm_bindgen]
impl EmdOutput {
    /// Dense optimal plan (n×m).
    #[wasm_bindgen(getter)]
    pub fn plan(&self) -> Vec<f64> {
        self.plan.clone()
    }
    /// Optimal cost.
    #[wasm_bindgen(getter)]
    pub fn cost(&self) -> f64 {
        self.cost
    }
    /// Source dual potential.
    #[wasm_bindgen(getter)]
    pub fn u(&self) -> Vec<f64> {
        self.u.clone()
    }
    /// Target dual potential.
    #[wasm_bindgen(getter)]
    pub fn v(&self) -> Vec<f64> {
        self.v.clone()
    }
    /// Simplex pivots performed.
    #[wasm_bindgen(getter)]
    pub fn pivots(&self) -> usize {
        self.pivots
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
    let r = emd(
        a,
        b,
        cost,
        &EmdOptions {
            max_pivots,
            ..Default::default()
        },
    )
    .map_err(err)?;
    Ok(EmdOutput {
        plan: r.plan,
        cost: r.cost,
        u: r.u,
        v: r.v,
        pivots: r.pivots,
    })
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
    wasserstein_1d(x, y, a, b, p).map_err(err)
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
    sliced_wasserstein(x, y, d, a, b, projections, p).map_err(err)
}

/// Unbalanced entropic OT. Returns `[transport_cost, mass, iterations, converged, f..., g...]`.
#[allow(clippy::too_many_arguments)]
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
    let opts = UnbalancedOptions {
        reg,
        reg_m,
        max_iter,
        tol,
        epsilon_scaling: if epsilon_scaling > 0.0 {
            Some(epsilon_scaling)
        } else {
            None
        },
    };
    let r = sinkhorn_unbalanced(a, b, cost, &opts).map_err(err)?;
    let mut out = Vec::with_capacity(4 + r.f.len() + r.g.len());
    out.push(r.transport_cost);
    out.push(r.mass);
    out.push(r.iterations as f64);
    out.push(if r.converged { 1.0 } else { 0.0 });
    out.extend_from_slice(&r.f);
    out.extend_from_slice(&r.g);
    Ok(out)
}

/// Fixed-support entropic barycenter. `hists` is `k × n` row-major.
/// `debiased = true` is **experimental** (Janati et al. 2020); plain IBP is the stable path.
#[allow(clippy::too_many_arguments)]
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
    let r = barycenter(
        hists,
        n,
        cost,
        weights,
        &BarycenterOptions {
            reg,
            max_iter,
            tol,
            debiased,
        },
    )
    .map_err(err)?;
    Ok(r.barycenter)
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
    let r = entropic_gromov_wasserstein(
        d1,
        p,
        d2,
        q,
        &GromovOptions {
            reg,
            max_iter,
            tol,
            inner_max_iter: 1000,
        },
    )
    .map_err(err)?;
    let mut out = Vec::with_capacity(3 + r.plan.len());
    out.push(r.gw_dist);
    out.push(r.iterations as f64);
    out.push(if r.converged { 1.0 } else { 0.0 });
    out.extend_from_slice(&r.plan);
    Ok(out)
}
