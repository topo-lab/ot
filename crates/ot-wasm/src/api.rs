//! Binding logic, kept free of `JsValue` so it is unit-testable natively.
//! `lib.rs` wraps every function here with `#[wasm_bindgen]` and maps
//! `OtError` to a JS `Error`.

use ot_core::barycenter::{barycenter, BarycenterOptions};
use ot_core::cost::{pairwise, Metric};
use ot_core::emd::{emd_sparse, verify, EmdOptions, EmdResult};
use ot_core::gromov::{entropic_gromov_wasserstein, GromovOptions};
use ot_core::linalg;
use ot_core::one_d::{sliced_wasserstein, wasserstein_1d};
use ot_core::persistence::{bottleneck, wasserstein, DiagramMatching};
use ot_core::sinkhorn::{
    plan_from_potentials, sinkhorn, sinkhorn_divergence, Method, SinkhornOptions,
};
use ot_core::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use ot_core::OtError;

/// `metric` code: 0 = squared Euclidean, 1 = Euclidean, 2 = Minkowski-p.
pub fn metric_from(code: u32, p: f64) -> Metric {
    match code {
        1 => Metric::Euclidean,
        2 => Metric::MinkowskiP(p),
        _ => Metric::SqEuclidean,
    }
}

/// Dense pairwise cost matrix.
pub fn pairwise_cost(
    x: &[f64],
    y: &[f64],
    d: usize,
    metric: u32,
    p: f64,
) -> Result<Vec<f64>, OtError> {
    pairwise(x, y, d, metric_from(metric, p))
}

fn sinkhorn_options(
    reg: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
    method: u32,
) -> SinkhornOptions {
    SinkhornOptions {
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
        // method 2: the stabilised iteration without over-relaxation
        overrelaxation: method != 2,
    }
}

/// Entropic OT, packed: `[transport_cost, dual_value, marginal_error,
/// iterations, converged (1 or 0), f (n), g (m)]`.
pub fn sinkhorn_solve(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
    method: u32,
) -> Result<Vec<f64>, OtError> {
    let r = sinkhorn(
        a,
        b,
        cost,
        &sinkhorn_options(reg, max_iter, tol, epsilon_scaling, method),
    )?;
    let mut out = Vec::with_capacity(5 + r.f.len() + r.g.len());
    out.extend_from_slice(&[
        r.transport_cost,
        r.dual_value,
        r.marginal_error,
        r.iterations as f64,
        f64::from(u8::from(r.converged)),
    ]);
    out.extend_from_slice(&r.f);
    out.extend_from_slice(&r.g);
    Ok(out)
}

/// Dense plan from potentials, with shape validation.
pub fn sinkhorn_plan(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    f: &[f64],
    g: &[f64],
    reg: f64,
) -> Result<Vec<f64>, OtError> {
    let n = a.len();
    let m = b.len();
    if f.len() != n {
        return Err(OtError::Shape {
            expected: n,
            got: f.len(),
            what: "f",
        });
    }
    if g.len() != m {
        return Err(OtError::Shape {
            expected: m,
            got: g.len(),
            what: "g",
        });
    }
    if cost.len() != n * m {
        return Err(OtError::Shape {
            expected: n * m,
            got: cost.len(),
            what: "cost",
        });
    }
    if !(reg > 0.0) {
        return Err(OtError::InvalidParameter("reg", reg));
    }
    Ok(plan_from_potentials(a, b, cost, f, g, reg))
}

/// Sinkhorn divergence: `[S, OT_xy, OT_xx, OT_yy]`.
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
) -> Result<Vec<f64>, OtError> {
    let (s, xy, xx, yy) = sinkhorn_divergence(
        a,
        b,
        c_xy,
        c_xx,
        c_yy,
        &sinkhorn_options(reg, max_iter, tol, epsilon_scaling, 0),
    )?;
    Ok(vec![s, xy, xx, yy])
}

/// Exact OT, packed: `[cost, pivots, k, support (k), mass (k), u (n), v (m)]`,
/// `support` the flat indices `i*m + j` of the plan's `k` non-zero entries
/// (increasing) and `mass` their values. `max_pivots` 0 = automatic.
pub fn emd_solve(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    max_pivots: usize,
) -> Result<Vec<f64>, OtError> {
    let r = emd_sparse(a, b, cost, &EmdOptions { max_pivots })?;
    let k = r.support.len();
    let mut out = Vec::with_capacity(3 + 2 * k + r.u.len() + r.v.len());
    out.extend_from_slice(&[r.cost, r.pivots as f64, k as f64]);
    out.extend(r.support.iter().map(|&e| e as f64));
    out.extend_from_slice(&r.mass);
    out.extend_from_slice(&r.u);
    out.extend_from_slice(&r.v);
    Ok(out)
}

/// LP-duality certificate of an exact solution given by its dense plan, cost
/// and potentials (the rule of `ot_core::emd::verify`): empty when it holds,
/// else the first violated condition.
pub fn emd_verify(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    plan: &[f64],
    total: f64,
    u: &[f64],
    v: &[f64],
    tol: f64,
) -> String {
    let r = EmdResult {
        plan: plan.to_vec(),
        cost: total,
        u: u.to_vec(),
        v: v.to_vec(),
        pivots: 0,
    };
    verify(a, b, cost, &r, tol).err().unwrap_or_default()
}

/// `W_p^p` on the line.
pub fn wasserstein_1d_solve(
    x: &[f64],
    y: &[f64],
    a: &[f64],
    b: &[f64],
    p: f64,
) -> Result<f64, OtError> {
    wasserstein_1d(x, y, a, b, p)
}

/// Sliced Wasserstein.
pub fn sliced_wasserstein_solve(
    x: &[f64],
    y: &[f64],
    d: usize,
    a: &[f64],
    b: &[f64],
    projections: &[f64],
    p: f64,
) -> Result<f64, OtError> {
    sliced_wasserstein(x, y, d, a, b, projections, p)
}

/// Unbalanced OT packed as `[transport_cost, mass, iterations, converged, f..., g...]`.
pub fn unbalanced_solve(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    reg: f64,
    reg_m: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
) -> Result<Vec<f64>, OtError> {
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
        overrelaxation: true,
    };
    let r = sinkhorn_unbalanced(a, b, cost, &opts)?;
    let mut out = Vec::with_capacity(4 + r.f.len() + r.g.len());
    out.push(r.transport_cost);
    out.push(r.mass);
    out.push(r.iterations as f64);
    out.push(if r.converged { 1.0 } else { 0.0 });
    out.extend_from_slice(&r.f);
    out.extend_from_slice(&r.g);
    Ok(out)
}

/// Fixed-support barycenter.
pub fn barycenter_solve(
    hists: &[f64],
    n: usize,
    cost: &[f64],
    weights: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    debiased: bool,
) -> Result<Vec<f64>, OtError> {
    Ok(barycenter(
        hists,
        n,
        cost,
        weights,
        &BarycenterOptions {
            reg,
            max_iter,
            tol,
            debiased,
            overrelaxation: true,
        },
    )?
    .barycenter)
}

/// Entropic GW packed as `[gw_dist, iterations, converged, plan...]`.
pub fn gromov_solve(
    d1: &[f64],
    p: &[f64],
    d2: &[f64],
    q: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, OtError> {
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
            mixed_precision: true,
        },
    )?;
    let mut out = Vec::with_capacity(3 + r.plan.len());
    out.push(r.gw_dist);
    out.push(r.iterations as f64);
    out.push(if r.converged { 1.0 } else { 0.0 });
    out.extend_from_slice(&r.plan);
    Ok(out)
}

/// `[distance, i0, j0, i1, j1, ...]` with `-1` for the diagonal (no pairs
/// when the distance is `+∞`).
fn pack_matching(r: DiagramMatching) -> Vec<f64> {
    let idx = |k: Option<usize>| k.map_or(-1.0, |k| k as f64);
    let mut out = Vec::with_capacity(1 + 2 * r.matching.len());
    out.push(r.distance);
    for (i, j) in r.matching {
        out.push(idx(i));
        out.push(idx(j));
    }
    out
}

/// Exact `W_q` between persistence diagrams (flat `[b, d, ...]`), packed as
/// `[distance, i0, j0, ...]`.
pub fn persistence_wasserstein_solve(
    dgm1: &[f64],
    dgm2: &[f64],
    order: f64,
    internal_p: f64,
) -> Result<Vec<f64>, OtError> {
    wasserstein(dgm1, dgm2, order, internal_p).map(pack_matching)
}

/// Exact bottleneck distance between persistence diagrams, packed as
/// `[distance, i0, j0, ...]`.
pub fn persistence_bottleneck_solve(dgm1: &[f64], dgm2: &[f64]) -> Result<Vec<f64>, OtError> {
    bottleneck(dgm1, dgm2).map(pack_matching)
}

/// `A · B` in f32 (`a` n×k, `b` k×m, row-major): `GpuMatmul`'s CPU path.
pub fn matmul_f32(a: &[f32], b: &[f32], n: usize, k: usize, m: usize) -> Result<Vec<f32>, OtError> {
    linalg::matmul_f32(a, b, n, k, m)
}
