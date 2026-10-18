//! wasm-bindgen surface for `ot-core`: the private layer under the
//! `@topolab/ot-wasm` TypeScript API (the package exports none of it).
//!
//! Conventions: flat `Float64Array` in, flat `Float64Array` out, row-major
//! matrices. Every function validates its input and throws rather than
//! trapping: a JS `RangeError` for an argument out of range, a JS `Error` for
//! a failure inside the engine, with `OtError`'s message in the TypeScript
//! API's parameter names ([`api::Failure`]). Numbers in messages are spelled
//! by JavaScript's `String(x)` (`Infinity`, `1e-7`), so Rust's float
//! formatting is not linked into the wasm. The logic lives in [`api`]
//! (natively testable); this file only adapts types.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]

pub mod api;

use std::cell::RefCell;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

thread_local! {
    /// The fast calling convention of `emd` (see [`api::EmdScratch`]).
    static EMD: RefCell<api::EmdScratch> = const { RefCell::new(api::EmdScratch::new()) };
    /// `randomDirections` in pieces (see [`api::DirectionsScratch`]).
    static DIRECTIONS: RefCell<api::DirectionsScratch> = const { RefCell::new(api::DirectionsScratch::new()) };
}

#[wasm_bindgen]
extern "C" {
    /// JavaScript's `String(x)`: the spelling of numbers in error messages.
    #[wasm_bindgen(js_name = String)]
    fn js_number(x: f64) -> String;

    /// A JavaScript number, for its methods.
    type JsNumber;

    /// `x.toExponential()`: as many digits as `x` needs.
    #[wasm_bindgen(method, js_name = toExponential)]
    fn to_exponential(this: &JsNumber) -> String;
}

/// JavaScript's own spelling of numbers (no Rust float formatting is
/// linked into the wasm).
struct Js;

impl ot_core::certificate::Spelling for Js {
    fn number(&self, x: f64) -> String {
        js_number(x)
    }
    fn exponential(&self, x: f64) -> String {
        JsValue::from_f64(x)
            .unchecked_into::<JsNumber>()
            .to_exponential()
    }
}

fn err(f: api::Failure) -> JsValue {
    if let ot_core::OtError::Allocation {
        phase,
        requested_bytes,
    } = f.error
    {
        return capacity_failure(phase, requested_bytes);
    }
    let message = f.message_with(js_number);
    if f.is_argument() {
        JsValue::from(js_sys::RangeError::new(&message))
    } else {
        JsValue::from(js_sys::Error::new(&message))
    }
}

/// Crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Dense pairwise cost matrix (n×m, row-major). `metric`: 0 = squared
/// Euclidean, 1 = Euclidean, 2 = the Minkowski distance `|x−y|_p`.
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

/// Entropic OT (log-domain Sinkhorn with ε-scaling). `cost` (`M`) is n×m row-major.
/// `epsilon_scaling` ≤ 0 disables scaling; `method` 0 = log (stabilised, over-relaxed),
/// 1 = dense, 2 = log without over-relaxation. Returns `[cost, dual_value,
/// marginal_error, iterations, converged (1 or 0), f (n), g (m)]` (one array,
/// so one copy out of wasm).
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
) -> Result<Vec<f64>, JsValue> {
    api::sinkhorn_solve(a, b, cost, reg, max_iter, tol, epsilon_scaling, method).map_err(err)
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

/// Small plans in one transfer: `[a, b, M, f, g]`. The arithmetic and
/// parameter checks are the existing plan path's; no approximation is added.
#[wasm_bindgen]
pub fn sinkhorn_plan_packed(
    values: &[f64],
    n: usize,
    m: usize,
    reg: f64,
) -> Result<Vec<f64>, JsValue> {
    let costs = n.saturating_mul(m);
    let expected = n.saturating_add(m).saturating_mul(2).saturating_add(costs);
    if n == 0 || m == 0 || values.len() != expected {
        return Err(err(api::Failure {
            error: ot_core::OtError::Shape {
                expected,
                got: values.len(),
                what: "packed plan",
            },
            names: api::SAME,
        }));
    }
    let (a, rest) = values.split_at(n);
    let (b, rest) = rest.split_at(m);
    let (cost, rest) = rest.split_at(costs);
    let (f, g) = rest.split_at(n);
    api::sinkhorn_plan(a, b, cost, f, g, reg).map_err(err)
}

/// Sinkhorn divergence with the status of its three solves. Returns `[S,
/// cost_xy, cost_xx, cost_yy, converged, marginal_error, iterations]`: 1 only
/// if all three converged, the largest marginal error, the total sweeps.
#[wasm_bindgen]
pub fn sinkhorn_divergence_detailed(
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
    api::sinkhorn_divergence_detailed(a, b, c_xy, c_xx, c_yy, reg, max_iter, tol, epsilon_scaling)
        .map_err(err)
}

/// Reserve at least `len` f64 slots of the exact solver's scratch buffer
/// (`len = 0` releases it) and return its byte address in wasm memory. The
/// address stays valid until the next `emd_reserve`; memory growth only
/// replaces the `ArrayBuffer` that views of it are built on.
#[wasm_bindgen]
pub fn emd_reserve(len: usize) -> Result<usize, JsValue> {
    EMD.with(|e| e.borrow_mut().try_reserve(len)).map_err(err)
}

/// Exact OT on the scratch buffer: `a` (n), `b` (m), `M` (`len`), then the
/// result `[cost, pivots, k, support (k), mass (k), u (n), v (m)]` is written
/// after them. Returns `k`; `-1` for an argument out of range and `-2` for a
/// failure inside the solver (message from `emd_error`). No allocation and
/// no copy beyond the caller's own when the solver's buffers already have
/// the size.
#[wasm_bindgen]
pub fn emd_run(n: usize, m: usize, len: usize, max_pivots: usize) -> i32 {
    EMD.with(|e| e.borrow_mut().run(n, m, len, max_pivots))
}

/// Message of the last `emd_run` that returned `-1` or `-2`.
#[wasm_bindgen]
pub fn emd_error() -> String {
    EMD.with(|e| e.borrow().error_with(js_number))
}

/// The LP-duality certificate of an exact OT result (`emdVerify`): `""`
/// when it holds, else the first violated condition; a `RangeError` for a
/// problem it cannot be checked against.
#[wasm_bindgen]
pub fn emd_verify(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    plan: &[f64],
    reported: f64,
    u: &[f64],
    v: &[f64],
    tol: f64,
) -> Result<String, JsValue> {
    api::emd_verify(a, b, cost, plan, reported, u, v, tol, &Js)
        .map_err(|m| JsValue::from(js_sys::RangeError::new(&m)))
}

/// Begin `randomDirections` in `d` dimensions for `seed` (a safe integer)
/// and write its first `rows` directions into the scratch buffer: returns
/// the buffer's byte address in wasm memory (valid until the next call), or
/// −1 with the message in `directions_error` (a `RangeError`).
#[wasm_bindgen]
pub fn directions_first(d: usize, seed: f64, rows: usize) -> f64 {
    DIRECTIONS.with(|s| s.borrow_mut().first(d, seed, rows))
}

/// The next `rows` directions of the stream `directions_first` began, as it.
#[wasm_bindgen]
pub fn directions_next(rows: usize) -> f64 {
    DIRECTIONS.with(|s| s.borrow_mut().next(rows))
}

/// Message of the last `directions_first` or `directions_next` that returned −1.
#[wasm_bindgen]
pub fn directions_error() -> String {
    DIRECTIONS.with(|s| s.borrow().error_with(js_number))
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

/// Unbalanced entropic OT. Returns `[cost, mass, iterations, converged, f..., g...]`.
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

/// Fixed-support entropic barycenter with its stopping diagnostics. Returns
/// `[iterations, converged, change, residual, barycenter...]`.
#[wasm_bindgen]
pub fn barycenter_detailed(
    hists: &[f64],
    n: usize,
    cost: &[f64],
    weights: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    debiased: bool,
) -> Result<Vec<f64>, JsValue> {
    api::barycenter_detailed(hists, n, cost, weights, reg, max_iter, tol, debiased).map_err(err)
}

/// Entropic Gromov–Wasserstein (experimental) between `(C1, a)` and
/// `(C2, b)`, with the inner budget, an initial coupling (empty: `a bᵀ /
/// Σa`) and its stopping diagnostics. Returns `[cost, iterations, converged,
/// change, marginal_error, plan...]`.
#[wasm_bindgen]
pub fn gromov_detailed(
    c1: &[f64],
    c2: &[f64],
    a: &[f64],
    b: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    inner_max_iter: usize,
    initial_plan: &[f64],
) -> Result<Vec<f64>, JsValue> {
    api::gromov_detailed(
        c1,
        c2,
        a,
        b,
        reg,
        max_iter,
        tol,
        inner_max_iter,
        initial_plan,
    )
    .map_err(err)
}

/// Exact Wasserstein distance `W_order` between persistence diagrams (flat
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

/// `A · B` in f32 for row-major `a` (n×k) and `b` (k×m), returned n×m:
/// the CPU path of `GpuMatmul` for products too small to repay a GPU round
/// trip (bit-identical to the naive f32 triple loop).
#[wasm_bindgen]
pub fn matmul_f32(a: &[f32], b: &[f32], n: usize, k: usize, m: usize) -> Result<Vec<f32>, JsValue> {
    api::matmul_f32(a, b, n, k, m).map_err(err)
}

/// Allocate an uninitialised numerical input buffer without Rust's OOM abort.
/// The generated shim takes ownership after JS fills it. Its element layout
/// is identical to this allocation; on an earlier copy failure JS frees it.
#[wasm_bindgen]
pub fn oom_reserve(elements: usize, element_bytes: usize) -> usize {
    fn reserve<T>(n: usize) -> usize {
        let mut buffer = Vec::<T>::new();
        if buffer.try_reserve_exact(n).is_err() {
            return 0;
        }
        let ptr = buffer.as_mut_ptr() as usize;
        core::mem::forget(buffer);
        ptr
    }
    match element_bytes {
        1 => reserve::<u8>(elements),
        4 => reserve::<u32>(elements),
        8 => reserve::<f64>(elements),
        _ => 0,
    }
}

fn capacity_failure(phase: &str, requested_bytes: usize) -> JsValue {
    fn attribute(object: &JsValue, key: &str, value: JsValue) {
        let _ = js_sys::Reflect::set(object, &JsValue::from_str(key), &value);
    }
    let error = js_sys::RangeError::new("allocation failed");
    let details = js_sys::Object::new();
    attribute(details.as_ref(), "phase", JsValue::from_str(phase));
    attribute(
        details.as_ref(),
        "requestedBytes",
        JsValue::from_f64(requested_bytes as f64),
    );
    attribute(error.as_ref(), "code", JsValue::from_str("TOO_LARGE"));
    attribute(error.as_ref(), "details", details.into());
    error.into()
}
