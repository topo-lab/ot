//! The native module of the `topolab-ot` Python package (`topolab_ot._native`).
//!
//! Each function takes arrays the Python layer (`topolab_ot/__init__.py`) has
//! already checked and converted to contiguous float64, copies them into Rust
//! vectors while it holds the GIL, releases the GIL around the engine call, and
//! moves the result vectors into NumPy arrays without copying them. The calls
//! reach `topolab-ot` as the wasm exports of the npm package do
//! (`crates/ot-wasm/src/api.rs`), with the same options, so the two packages
//! compute the same thing.
//!
//! Errors: an argument out of range is a `ValueError` (npm: `RangeError`), a
//! failure inside the engine (the exact solver's pivot limit) a `RuntimeError`
//! (npm: `Error`), a buffer that cannot be held a `MemoryError`. Messages are
//! the engine's, with the Python package's parameter names and numbers spelled
//! as JavaScript's `String(x)` spells them, so that they read as npm's.

// Results are the tuples the Python layer unpacks.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::panic::{catch_unwind, AssertUnwindSafe};

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use ot_core::barycenter::{barycenter, BarycenterOptions};
use ot_core::certificate::{self, Claim, JsSpelling, Rejection, Spelling};
use ot_core::cost::{pairwise, Metric};
use ot_core::directions::Directions;
use ot_core::emd::{EmdOptions, EmdSolver};
use ot_core::gromov::{entropic_gromov_wasserstein, GromovOptions};
use ot_core::one_d::{sliced_wasserstein, wasserstein_1d};
use ot_core::persistence::{bottleneck, wasserstein, DiagramMatching};
use ot_core::sinkhorn::{
    plan_from_potentials, sinkhorn, symmetric_sinkhorn, Method, SinkhornOptions,
};
use ot_core::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use ot_core::OtError;

mod names;
use names::{Names, COMMON, DIAGRAMS, DIVERGENCE_XX, DIVERGENCE_XY, DIVERGENCE_YY, GROMOV};
use names::{PAIRWISE, SAME, TRANSPORT, UNBALANCED};

/// JavaScript's `String(x)`.
fn js(x: f64) -> String {
    JsSpelling.number(x)
}

/// An engine error with the names of the function it came from.
struct Failure {
    error: OtError,
    names: Names,
}

impl Failure {
    fn public(&self, name: &'static str) -> &'static str {
        self.names
            .iter()
            .chain(COMMON)
            .find(|(from, _)| *from == name)
            .map_or(name, |&(_, to)| to)
    }

    /// The message, as `api::Failure::message_with` of the wasm bindings
    /// builds it, in this package's names.
    fn message(&self) -> String {
        let r = |w| self.public(w);
        let renamed = match self.error.clone() {
            OtError::Shape {
                expected,
                got,
                what,
            } => OtError::Shape {
                expected,
                got,
                what: r(what),
            },
            OtError::Empty(w) => OtError::Empty(r(w)),
            OtError::InvalidWeights(w) => OtError::InvalidWeights(r(w)),
            OtError::InvalidParameter { name, value, valid } => OtError::InvalidParameter {
                name: r(name),
                value,
                valid,
            },
            OtError::InvalidEntry {
                what,
                index,
                value,
                valid,
            } => OtError::InvalidEntry {
                what: r(what),
                index,
                value,
                valid,
            },
            OtError::InvalidDiagram(w) => OtError::InvalidDiagram(r(w)),
            OtError::InvalidCost if r("cost") != "cost" => {
                return format!("{}: cost matrix must be finite", r("cost"));
            }
            e => e,
        };
        names::python_names(&renamed.message_with(js))
    }

    fn is_argument(&self) -> bool {
        !matches!(self.error, OtError::IterationLimit)
    }

    fn into_py(self) -> PyErr {
        let message = self.message();
        if self.is_argument() {
            PyValueError::new_err(message)
        } else {
            PyRuntimeError::new_err(message)
        }
    }
}

fn named(names: Names) -> impl Fn(OtError) -> Failure {
    move |error| Failure { error, names }
}

/// What can go wrong in a call: an engine error, a buffer that cannot be
/// held, or a panic (a defect, never expected).
enum CallError {
    Engine(Failure),
    /// A failure inside the engine with its own message (a `RuntimeError`).
    Solver(String),
    Memory(String),
    Panic(String),
}

impl From<Failure> for CallError {
    fn from(f: Failure) -> Self {
        CallError::Engine(f)
    }
}

impl CallError {
    fn into_py(self, function: &str) -> PyErr {
        match self {
            CallError::Engine(f) => f.into_py(),
            CallError::Solver(message) => PyRuntimeError::new_err(message),
            CallError::Memory(what) => PyMemoryError::new_err(format!(
                "{function}: input too large for memory while building {what}. \
                 Use fewer points or samples, or smaller matrices."
            )),
            CallError::Panic(message) => PyRuntimeError::new_err(format!(
                "{function}: internal error in the engine ({message}); please report it"
            )),
        }
    }
}

/// Run `f` without the GIL, turning a panic into an error: the standard
/// library's "capacity overflow" (a buffer whose size has no layout) is a
/// `MemoryError`, any other panic a `RuntimeError` that names it.
fn engine<T: Send>(
    py: Python<'_>,
    function: &str,
    f: impl FnOnce() -> Result<T, CallError> + Send,
) -> PyResult<T> {
    let r = py.detach(|| catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| Err(caught(&*p))));
    r.map_err(|e| e.into_py(function))
}

/// The error a caught panic stands for.
fn caught(payload: &(dyn std::any::Any + Send)) -> CallError {
    if ot_core_capacity_overflow(payload) {
        CallError::Memory("a buffer".into())
    } else {
        CallError::Panic(panic_message(payload))
    }
}

fn ot_core_capacity_overflow(payload: &(dyn std::any::Any + Send)) -> bool {
    let m = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
    m == Some("capacity overflow")
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic".into())
}

/// A copy of a NumPy array the engine can read without the GIL, or a
/// `MemoryError` when it cannot be held.
fn copy(a: &PyReadonlyArray1<'_, f64>, function: &str, what: &str) -> PyResult<Vec<f64>> {
    let s = a.as_slice()?;
    let mut v = Vec::new();
    v.try_reserve_exact(s.len())
        .map_err(|_| CallError::Memory(format!("a copy of {what}")).into_py(function))?;
    v.extend_from_slice(s);
    Ok(v)
}

fn array<'py>(py: Python<'py>, v: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, v)
}

/// The version of this package (equal to the crate's).
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// JavaScript's `String(x)`, for messages built in Python.
#[pyfunction]
fn js_number(x: f64) -> String {
    js(x)
}

/// `metric` code: 0 = squared Euclidean, 1 = Euclidean, 2 = Minkowski.
#[pyfunction]
fn pairwise_cost<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    d: usize,
    metric: u32,
    p: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    const F: &str = "pairwise_cost";
    let (x, y) = (copy(&x, F, "x")?, copy(&y, F, "y")?);
    let metric = match metric {
        1 => Metric::Euclidean,
        2 => Metric::Minkowski(p),
        _ => Metric::SqEuclidean,
    };
    let out = engine(py, F, move || {
        Ok(pairwise(&x, &y, d, metric).map_err(named(PAIRWISE))?)
    })?;
    Ok(array(py, out))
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
        method: if method == 1 || method == 3 {
            Method::Dense
        } else {
            Method::Log
        },
        epsilon_scaling: (epsilon_scaling > 0.0).then_some(epsilon_scaling),
        check_every: 10,
        // methods 2 and 3: log and dense without over-relaxation
        overrelaxation: method != 2 && method != 3,
    }
}

type Solve<'py> = (
    f64,
    f64,
    f64,
    usize,
    bool,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Entropic OT: `(cost, dual_value, marginal_error, iterations, converged, f, g)`.
/// `method` 0 = log, 1 = dense, 2 = log without over-relaxation, 3 = dense without.
#[pyfunction]
fn sinkhorn_solve<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    cost: PyReadonlyArray1<'py, f64>,
    reg: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
    method: u32,
) -> PyResult<Solve<'py>> {
    const F: &str = "sinkhorn";
    let (a, b, c) = (copy(&a, F, "a")?, copy(&b, F, "b")?, copy(&cost, F, "M")?);
    let opts = sinkhorn_options(reg, max_iter, tol, epsilon_scaling, method);
    let r = engine(py, F, move || {
        Ok(sinkhorn(&a, &b, &c, &opts).map_err(named(TRANSPORT))?)
    })?;
    Ok((
        r.transport_cost,
        r.dual_value,
        r.marginal_error,
        r.iterations,
        r.converged,
        array(py, r.f),
        array(py, r.g),
    ))
}

/// The dense plan from potentials, with the checks of the wasm export.
#[pyfunction]
fn sinkhorn_plan<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    cost: PyReadonlyArray1<'py, f64>,
    f: PyReadonlyArray1<'py, f64>,
    g: PyReadonlyArray1<'py, f64>,
    reg: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    const F: &str = "sinkhorn_plan";
    let (a, b, c) = (copy(&a, F, "a")?, copy(&b, F, "b")?, copy(&cost, F, "M")?);
    let (f, g) = (copy(&f, F, "f")?, copy(&g, F, "g")?);
    let out = engine(py, F, move || {
        let (n, m) = (a.len(), b.len());
        let fail = named(TRANSPORT);
        if f.len() != n {
            return Err(fail(OtError::Shape {
                expected: n as u64,
                got: f.len(),
                what: "f",
            })
            .into());
        }
        if g.len() != m {
            return Err(fail(OtError::Shape {
                expected: m as u64,
                got: g.len(),
                what: "g",
            })
            .into());
        }
        if c.len() as u64 != ot_core::matrix_len(n, m) {
            return Err(fail(OtError::Shape {
                expected: ot_core::matrix_len(n, m),
                got: c.len(),
                what: "cost",
            })
            .into());
        }
        ot_core::check_reg(reg).map_err(&fail)?;
        for (w, what) in [(&a, "a"), (&b, "b")] {
            if w.iter().any(|&x| !(x >= 0.0 && x.is_finite())) {
                return Err(fail(OtError::InvalidWeights(what)).into());
            }
        }
        let plan = plan_from_potentials(&a, &b, &c, &f, &g, reg).map_err(&fail)?;
        if plan.iter().any(|p| !p.is_finite()) {
            return Err(fail(OtError::Unrepresentable(
                "a plan entry a_i b_j exp((f_i + g_j − M_ij) / reg) overflows: \
                 f and g are too large for this M and reg (pass the potentials of a solve of this problem)",
            ))
            .into());
        }
        Ok(plan)
    })?;
    Ok(array(py, out))
}

/// Sinkhorn divergence: `(divergence, cost_xy, cost_xx, cost_yy, converged,
/// marginal_error, iterations)`.
#[pyfunction]
fn sinkhorn_divergence<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    c_xy: PyReadonlyArray1<'py, f64>,
    c_xx: PyReadonlyArray1<'py, f64>,
    c_yy: PyReadonlyArray1<'py, f64>,
    reg: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
) -> PyResult<(f64, f64, f64, f64, bool, f64, usize)> {
    const F: &str = "sinkhorn_divergence";
    let (a, b) = (copy(&a, F, "a")?, copy(&b, F, "b")?);
    let (xy, xx, yy) = (
        copy(&c_xy, F, "MXY")?,
        copy(&c_xx, F, "MXX")?,
        copy(&c_yy, F, "MYY")?,
    );
    let opts = sinkhorn_options(reg, max_iter, tol, epsilon_scaling, 0);
    engine(py, F, move || {
        let xy = sinkhorn(&a, &b, &xy, &opts).map_err(named(DIVERGENCE_XY))?;
        let xx = symmetric_sinkhorn(&a, &xx, &opts).map_err(named(DIVERGENCE_XX))?;
        let yy = symmetric_sinkhorn(&b, &yy, &opts).map_err(named(DIVERGENCE_YY))?;
        let errors = [xy.marginal_error, xx.marginal_error, yy.marginal_error];
        let marginal_error = if errors.iter().any(|e| e.is_nan()) {
            f64::NAN
        } else {
            errors.into_iter().fold(0.0, f64::max)
        };
        let divergence = xy.transport_cost - 0.5 * (xx.transport_cost + yy.transport_cost);
        let converged = xy.converged && xx.converged && yy.converged && divergence.is_finite();
        Ok((
            divergence,
            xy.transport_cost,
            xx.transport_cost,
            yy.transport_cost,
            converged,
            marginal_error,
            xy.iterations + xx.iterations + yy.iterations,
        ))
    })
}

/// Unbalanced OT: `(cost, mass, iterations, converged, f, g)`.
#[pyfunction]
fn unbalanced_solve<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    cost: PyReadonlyArray1<'py, f64>,
    reg: f64,
    reg_m: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
) -> PyResult<(
    f64,
    f64,
    usize,
    bool,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    const F: &str = "sinkhorn_unbalanced";
    let (a, b, c) = (copy(&a, F, "a")?, copy(&b, F, "b")?, copy(&cost, F, "M")?);
    let opts = UnbalancedOptions {
        reg,
        reg_m,
        max_iter,
        tol,
        epsilon_scaling: (epsilon_scaling > 0.0).then_some(epsilon_scaling),
        overrelaxation: true,
    };
    let r = engine(py, F, move || {
        Ok(sinkhorn_unbalanced(&a, &b, &c, &opts).map_err(named(UNBALANCED))?)
    })?;
    Ok((
        r.transport_cost,
        r.mass,
        r.iterations,
        r.converged,
        array(py, r.f),
        array(py, r.g),
    ))
}

type Emd<'py> = (
    f64,
    usize,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Exact OT: `(cost, pivots, support, mass, u, v, plan)`, the plan dense and flat.
#[pyfunction]
fn emd<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    cost: PyReadonlyArray1<'py, f64>,
    max_pivots: usize,
) -> PyResult<Emd<'py>> {
    const F: &str = "emd";
    let (a, b, c) = (copy(&a, F, "a")?, copy(&b, F, "b")?, copy(&cost, F, "M")?);
    let (n, m) = (a.len(), b.len());
    let r = engine(py, F, move || {
        let mut solver = EmdSolver::new();
        let r = match solver.solve(&a, &b, &c, &EmdOptions { max_pivots }) {
            Ok(r) => r,
            Err(OtError::IterationLimit) => {
                // the solver's own limit is the pivot guard of the options
                let limit = if max_pivots == 0 {
                    "default, 100 · (n + m) · max(n, m)".to_string()
                } else {
                    js(max_pivots as f64)
                };
                return Err(CallError::Solver(format!(
                    "the pivot limit (max_pivots {limit}) was reached before optimality"
                )));
            }
            Err(e) => return Err(named(TRANSPORT)(e).into()),
        };
        let mut plan = Vec::new();
        plan.try_reserve_exact(n * m)
            .map_err(|_| CallError::Memory("the transport plan".into()))?;
        plan.resize(n * m, 0.0);
        for (&e, &x) in r.support.iter().zip(&r.mass) {
            plan[e] = x;
        }
        let support: Vec<u32> = r.support.iter().map(|&e| e as u32).collect();
        Ok((
            r.cost,
            r.pivots,
            support,
            r.mass.clone(),
            r.u.clone(),
            r.v.clone(),
            plan,
        ))
    });
    let (cost, pivots, support, mass, u, v, plan) = r?;
    Ok((
        cost,
        pivots,
        PyArray1::from_vec(py, support),
        array(py, mass),
        array(py, u),
        array(py, v),
        array(py, plan),
    ))
}

/// `emd_verify`: `""` when the certificate holds, else the first violated
/// condition; a `ValueError` for a problem it cannot be checked against.
#[pyfunction]
fn emd_verify<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    cost: PyReadonlyArray1<'py, f64>,
    plan: PyReadonlyArray1<'py, f64>,
    reported: f64,
    u: PyReadonlyArray1<'py, f64>,
    v: PyReadonlyArray1<'py, f64>,
    tol: f64,
) -> PyResult<String> {
    const F: &str = "emd_verify";
    let (a, b, c) = (copy(&a, F, "a")?, copy(&b, F, "b")?, copy(&cost, F, "M")?);
    let (plan, u, v) = (
        copy(&plan, F, "plan")?,
        copy(&u, F, "u")?,
        copy(&v, F, "v")?,
    );
    // through engine(), so that a panic is classified as for every other call
    let r = engine(py, F, move || {
        let claim = Claim {
            plan: &plan,
            cost: reported,
            u: &u,
            v: &v,
        };
        Ok(match certificate::verify(&a, &b, &c, claim, tol) {
            Ok(()) => Ok(String::new()),
            Err(Rejection::Violation(v)) => Ok(v.message_with(&JsSpelling)),
            Err(Rejection::Problem(p)) => Err(p.message_with(&JsSpelling)),
            // a kind of rejection added later: refused, with its message
            Err(r) => Err(r.message_with(&JsSpelling)),
        })
    })?;
    r.map_err(|message| PyValueError::new_err(names::python_names(&message)))
}

/// `count` directions in `d` dimensions for `seed` (checked by the caller to
/// be a safe integer), flat.
#[pyfunction]
fn random_directions<'py>(
    py: Python<'py>,
    count: usize,
    d: usize,
    seed: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    const F: &str = "random_directions";
    let out = engine(py, F, move || {
        if !(seed.fract() == 0.0 && seed.abs() <= 9_007_199_254_740_991.0) {
            return Err(named(SAME)(OtError::InvalidParameter {
                name: "seed",
                value: seed,
                valid: "a safe integer",
            })
            .into());
        }
        let mut stream = Directions::new(d, seed as i64).map_err(named(SAME))?;
        let len = count.saturating_mul(d);
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| CallError::Memory("directions".into()))?;
        out.resize(len, 0.0);
        stream.fill(&mut out);
        Ok(out)
    })?;
    Ok(array(py, out))
}

/// `W_p^p` on the line.
#[pyfunction]
fn wasserstein_1d_solve<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    p: f64,
) -> PyResult<f64> {
    const F: &str = "wasserstein_1d";
    let (x, y) = (copy(&x, F, "x")?, copy(&y, F, "y")?);
    let (a, b) = (copy(&a, F, "a")?, copy(&b, F, "b")?);
    engine(py, F, move || {
        Ok(wasserstein_1d(&x, &y, &a, &b, p).map_err(named(SAME))?)
    })
}

/// Sliced Wasserstein.
#[pyfunction]
fn sliced_wasserstein_solve<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    d: usize,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    projections: PyReadonlyArray1<'py, f64>,
    p: f64,
) -> PyResult<f64> {
    const F: &str = "sliced_wasserstein";
    let (x, y) = (copy(&x, F, "x")?, copy(&y, F, "y")?);
    let (a, b) = (copy(&a, F, "a")?, copy(&b, F, "b")?);
    let pr = copy(&projections, F, "projections")?;
    engine(py, F, move || {
        Ok(sliced_wasserstein(&x, &y, d, &a, &b, &pr, p).map_err(named(SAME))?)
    })
}

/// Fixed-support barycenter: `(iterations, converged, change, residual, barycenter)`.
#[pyfunction]
fn barycenter_solve<'py>(
    py: Python<'py>,
    hists: PyReadonlyArray1<'py, f64>,
    n: usize,
    cost: PyReadonlyArray1<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    reg: f64,
    max_iter: usize,
    tol: f64,
    debiased: bool,
) -> PyResult<(usize, bool, f64, f64, Bound<'py, PyArray1<f64>>)> {
    const F: &str = "barycenter";
    let (h, c) = (copy(&hists, F, "hists")?, copy(&cost, F, "M")?);
    let w = copy(&weights, F, "weights")?;
    let r = engine(py, F, move || {
        let opts = BarycenterOptions {
            reg,
            max_iter,
            tol,
            debiased,
            overrelaxation: true,
        };
        Ok(barycenter(&h, n, &c, &w, &opts).map_err(named(TRANSPORT))?)
    })?;
    Ok((
        r.iterations,
        r.converged,
        r.change,
        r.residual,
        array(py, r.barycenter),
    ))
}

/// Entropic GW between `(C1, a)` and `(C2, b)`: `(cost, iterations,
/// converged, change, marginal_error, plan)`; an empty `initial_plan` is
/// the product start.
#[pyfunction]
fn gromov_solve<'py>(
    py: Python<'py>,
    c1: PyReadonlyArray1<'py, f64>,
    c2: PyReadonlyArray1<'py, f64>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    reg: f64,
    max_iter: usize,
    tol: f64,
    inner_max_iter: usize,
    initial_plan: PyReadonlyArray1<'py, f64>,
) -> PyResult<(f64, usize, bool, f64, f64, Bound<'py, PyArray1<f64>>)> {
    const F: &str = "gromov_wasserstein";
    let (c1, c2) = (copy(&c1, F, "C1")?, copy(&c2, F, "C2")?);
    let (a, b) = (copy(&a, F, "a")?, copy(&b, F, "b")?);
    let start = copy(&initial_plan, F, "initial_plan")?;
    let r = engine(py, F, move || {
        let opts = GromovOptions {
            reg,
            max_iter,
            tol,
            inner_max_iter,
            mixed_precision: true,
            initial_plan: (!start.is_empty()).then_some(start),
        };
        Ok(entropic_gromov_wasserstein(&c1, &a, &c2, &b, &opts).map_err(named(GROMOV))?)
    })?;
    Ok((
        r.gw_dist,
        r.iterations,
        r.converged,
        r.change,
        r.marginal_error,
        array(py, r.plan),
    ))
}

/// `(distance, matching)`, the matching flat `[i0, j0, i1, j1, …]` with −1
/// for the diagonal.
fn matching<'py>(py: Python<'py>, r: DiagramMatching) -> (f64, Bound<'py, PyArray1<i32>>) {
    let idx = |k: Option<usize>| k.map_or(-1, |k| k as i32);
    let mut out = Vec::with_capacity(2 * r.matching.len());
    for (i, j) in r.matching {
        out.push(idx(i));
        out.push(idx(j));
    }
    (r.distance, PyArray1::from_vec(py, out))
}

/// Exact `W_order` between persistence diagrams.
#[pyfunction]
fn diagram_wasserstein<'py>(
    py: Python<'py>,
    dgm1: PyReadonlyArray1<'py, f64>,
    dgm2: PyReadonlyArray1<'py, f64>,
    order: f64,
    internal_p: f64,
) -> PyResult<(f64, Bound<'py, PyArray1<i32>>)> {
    const F: &str = "diagram_wasserstein";
    let (d, e) = (copy(&dgm1, F, "D")?, copy(&dgm2, F, "E")?);
    let r = engine(py, F, move || {
        Ok(wasserstein(&d, &e, order, internal_p).map_err(named(DIAGRAMS))?)
    })?;
    Ok(matching(py, r))
}

/// Exact bottleneck distance between persistence diagrams.
#[pyfunction]
fn diagram_bottleneck<'py>(
    py: Python<'py>,
    dgm1: PyReadonlyArray1<'py, f64>,
    dgm2: PyReadonlyArray1<'py, f64>,
) -> PyResult<(f64, Bound<'py, PyArray1<i32>>)> {
    const F: &str = "diagram_bottleneck";
    let (d, e) = (copy(&dgm1, F, "D")?, copy(&dgm2, F, "E")?);
    let r = engine(py, F, move || {
        Ok(bottleneck(&d, &e).map_err(named(DIAGRAMS))?)
    })?;
    Ok(matching(py, r))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(js_number, m)?)?;
    m.add_function(wrap_pyfunction!(pairwise_cost, m)?)?;
    m.add_function(wrap_pyfunction!(sinkhorn_solve, m)?)?;
    m.add_function(wrap_pyfunction!(sinkhorn_plan, m)?)?;
    m.add_function(wrap_pyfunction!(sinkhorn_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(unbalanced_solve, m)?)?;
    m.add_function(wrap_pyfunction!(emd, m)?)?;
    m.add_function(wrap_pyfunction!(emd_verify, m)?)?;
    m.add_function(wrap_pyfunction!(random_directions, m)?)?;
    m.add_function(wrap_pyfunction!(wasserstein_1d_solve, m)?)?;
    m.add_function(wrap_pyfunction!(sliced_wasserstein_solve, m)?)?;
    m.add_function(wrap_pyfunction!(barycenter_solve, m)?)?;
    m.add_function(wrap_pyfunction!(gromov_solve, m)?)?;
    m.add_function(wrap_pyfunction!(diagram_wasserstein, m)?)?;
    m.add_function(wrap_pyfunction!(diagram_bottleneck, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buffer whose size has no layout panics with "capacity overflow".
    fn capacity_overflow() -> Box<dyn std::any::Any + Send> {
        let n = std::hint::black_box(usize::MAX);
        catch_unwind(|| Vec::<f64>::with_capacity(n)).unwrap_err()
    }

    #[test]
    fn a_capacity_overflow_is_a_memory_error_and_other_panics_are_not() {
        assert!(matches!(
            caught(&*capacity_overflow()),
            CallError::Memory(_)
        ));
        let other = catch_unwind(|| panic!("index out of bounds")).unwrap_err();
        assert!(matches!(caught(&*other), CallError::Panic(m) if m == "index out of bounds"));
    }
}
