//! Binding logic, kept free of `JsValue` so it is unit-testable natively.
//! `lib.rs` wraps every function here with `#[wasm_bindgen]` and turns a
//! [`Failure`] into a JS `RangeError` (an argument out of range) or `Error`
//! (a failure inside the engine).
//!
//! `ot-core` names parameters as its Rust code does (`cost`, `reg_m`,
//! `dgm1`); each export here carries the names of the TypeScript API
//! (`M`, `regM`, `D`) for its messages ([`Names`]).

use ot_core::barycenter::{barycenter, BarycenterOptions};
use ot_core::certificate::{self, Claim, Rejection, Spelling};
use ot_core::cost::{pairwise, Metric};
use ot_core::directions::Directions;
use ot_core::emd::{EmdOptions, EmdSolver};
use ot_core::gromov::{entropic_gromov_wasserstein, GromovOptions};
use ot_core::linalg;
use ot_core::one_d::{sliced_wasserstein, wasserstein_1d};
use ot_core::persistence::{bottleneck, wasserstein, DiagramMatching};
use ot_core::sinkhorn::{
    plan_from_potentials, sinkhorn, symmetric_sinkhorn, Method, SinkhornOptions,
};
use ot_core::unbalanced::{sinkhorn_unbalanced, UnbalancedOptions};
use ot_core::OtError;

/// Parameter names of one export: `(ot-core's name, the TypeScript API's)`.
pub type Names = &'static [(&'static str, &'static str)];

/// Names every export translates the same way (after its own).
pub const COMMON: Names = &[
    ("max_iter", "maxIter"),
    ("epsilon_scaling", "epsilonScaling"),
];
/// No names of its own (the TypeScript names are `ot-core`'s).
pub const SAME: Names = &[];
/// `pairwiseCost(x, y)`: `ot-core`'s `x` and `y` are the clouds' `coords`.
pub const PAIRWISE: Names = &[("x", "x.coords"), ("y", "y.coords")];
/// Exports with one cost matrix, `M`.
pub const TRANSPORT: Names = &[("cost", "M")];
/// `sinkhornUnbalanced`.
pub const UNBALANCED: Names = &[("cost", "M"), ("reg_m", "regM")];
/// `sinkhornDivergence`, solve between `a` and `b`.
pub const DIVERGENCE_XY: Names = &[("cost", "MXY")];
/// `sinkhornDivergence`, solve of `a` with itself.
pub const DIVERGENCE_XX: Names = &[("cost", "MXX")];
/// `sinkhornDivergence`, solve of `b` with itself (`ot-core` calls its one
/// weight vector `a`).
pub const DIVERGENCE_YY: Names = &[("cost", "MYY"), ("a", "b")];
/// `gromovWasserstein(C1, C2, a, b)`: `ot-core` calls the weights `p`, `q`.
pub const GROMOV: Names = &[
    ("d1", "C1"),
    ("d2", "C2"),
    ("p", "a"),
    ("q", "b"),
    ("initial_plan", "initialPlan"),
    (
        "initial_plan_marginal_error",
        "the marginal error of initialPlan",
    ),
];
/// `diagramWasserstein(D, E)` and `diagramBottleneck(D, E)`.
pub const DIAGRAMS: Names = &[("dgm1", "D"), ("dgm2", "E"), ("internal_p", "internalP")];

/// An `ot-core` error on its way to JavaScript, with the names of the
/// export it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Failure {
    /// The engine's error, with its own parameter names.
    pub error: OtError,
    /// The export's names for them.
    pub names: Names,
}

impl Failure {
    /// `true` when an argument is out of range (a JS `RangeError`); `false`
    /// for a failure inside the engine (a JS `Error`): the exact solver's
    /// pivot guard.
    pub fn is_argument(&self) -> bool {
        !matches!(self.error, OtError::IterationLimit)
    }

    /// `name` as the export calls it.
    pub fn public(&self, name: &'static str) -> &'static str {
        self.names
            .iter()
            .chain(COMMON)
            .find(|(from, _)| *from == name)
            .map_or(name, |&(_, to)| to)
    }

    /// The message, with the export's parameter names and every number
    /// spelled by `num` (see [`OtError::message_with`]). A non-finite cost
    /// matrix is named when the export has one cost-matrix argument.
    pub fn message_with(&self, num: impl Fn(f64) -> String) -> String {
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
        renamed.message_with(num)
    }
}

/// Attach an export's names to `ot-core`'s errors.
fn named(names: Names) -> impl Fn(OtError) -> Failure {
    move |error| Failure { error, names }
}

/// `metric` code: 0 = squared Euclidean, 1 = Euclidean, 2 = the Minkowski
/// distance `|x − y|_p`.
pub fn metric_from(code: u32, p: f64) -> Metric {
    match code {
        1 => Metric::Euclidean,
        2 => Metric::Minkowski(p),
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
) -> Result<Vec<f64>, Failure> {
    pairwise(x, y, d, metric_from(metric, p)).map_err(named(PAIRWISE))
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
        epsilon_scaling: if epsilon_scaling > 0.0 {
            Some(epsilon_scaling)
        } else {
            None
        },
        check_every: 10,
        // methods 2 and 3: log and dense without over-relaxation
        overrelaxation: method != 2 && method != 3,
    }
}

/// Entropic OT, packed: `[cost, dual_value, marginal_error, iterations,
/// converged (1 or 0), f (n), g (m)]`.
pub fn sinkhorn_solve(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
    method: u32,
) -> Result<Vec<f64>, Failure> {
    let r = sinkhorn(
        a,
        b,
        cost,
        &sinkhorn_options(reg, max_iter, tol, epsilon_scaling, method),
    )
    .map_err(named(TRANSPORT))?;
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

/// Dense plan from potentials, with shape validation. The weights must be
/// finite and non-negative; a plan entry that overflows is refused (finite
/// potentials too large for this cost and `reg`, such as `f = [1e300, 0]`),
/// as non-finite potentials are by the TypeScript API.
pub fn sinkhorn_plan(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    f: &[f64],
    g: &[f64],
    reg: f64,
) -> Result<Vec<f64>, Failure> {
    let n = a.len();
    let m = b.len();
    let fail = named(TRANSPORT);
    if f.len() != n {
        return Err(fail(OtError::Shape {
            expected: n as u64,
            got: f.len(),
            what: "f",
        }));
    }
    if g.len() != m {
        return Err(fail(OtError::Shape {
            expected: m as u64,
            got: g.len(),
            what: "g",
        }));
    }
    if cost.len() as u64 != ot_core::matrix_len(n, m) {
        return Err(fail(OtError::Shape {
            expected: ot_core::matrix_len(n, m),
            got: cost.len(),
            what: "cost",
        }));
    }
    // the solvers' check: an infinite reg is refused here too
    ot_core::check_reg(reg).map_err(&fail)?;
    for (w, what) in [(a, "a"), (b, "b")] {
        if w.iter().any(|&x| !(x >= 0.0 && x.is_finite())) {
            return Err(fail(OtError::InvalidWeights(what)));
        }
    }
    let plan = plan_from_potentials(a, b, cost, f, g, reg).map_err(&fail)?;
    // With finite inputs an entry is not finite only where it overflows.
    if plan.iter().any(|p| !p.is_finite()) {
        return Err(fail(OtError::Unrepresentable(
            "a plan entry a_i b_j exp((f_i + g_j − M_ij) / reg) overflows: \
             f and g are too large for this M and reg (pass the potentials of a solve of this problem)",
        )));
    }
    Ok(plan)
}

/// Sinkhorn divergence (transport-cost form) with the status of its three
/// solves: `[S, cost_xy, cost_xx, cost_yy, converged, marginal_error,
/// iterations]`, where `converged` is 1 only if all three converged and `S`
/// is finite,
/// `marginal_error` is their largest (NaN if any is NaN) and `iterations`
/// their sum. The same solves as `ot_core::sinkhorn::sinkhorn_divergence`;
/// each names its own cost matrix in an error.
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
) -> Result<Vec<f64>, Failure> {
    let opts = sinkhorn_options(reg, max_iter, tol, epsilon_scaling, 0);
    let xy = sinkhorn(a, b, c_xy, &opts).map_err(named(DIVERGENCE_XY))?;
    let xx = symmetric_sinkhorn(a, c_xx, &opts).map_err(named(DIVERGENCE_XX))?;
    let yy = symmetric_sinkhorn(b, c_yy, &opts).map_err(named(DIVERGENCE_YY))?;
    // `f64::max` drops a NaN operand; a NaN residual must stay visible, so
    // that `converged` is exactly `marginal_error <= tol` here as well.
    let errors = [xy.marginal_error, xx.marginal_error, yy.marginal_error];
    let marginal_error = if errors.iter().any(|e| e.is_nan()) {
        f64::NAN
    } else {
        errors.into_iter().fold(0.0, f64::max)
    };
    let divergence = xy.transport_cost - 0.5 * (xx.transport_cost + yy.transport_cost);
    // a divergence that overflows is not a result, as a cost is not
    let converged = xy.converged && xx.converged && yy.converged && divergence.is_finite();
    Ok(vec![
        divergence,
        xy.transport_cost,
        xx.transport_cost,
        yy.transport_cost,
        f64::from(u8::from(converged)),
        marginal_error,
        (xy.iterations + xx.iterations + yy.iterations) as f64,
    ])
}

/// Exact OT through one buffer the caller keeps (the fast calling
/// convention of `emd`): the inputs are written into the buffer, the result
/// is read from it, and the solver keeps its own buffers too, so a repeated
/// solve of the same size allocates nothing and copies nothing more than the
/// inputs in and the result out.
///
/// Layout: `a` (n), `b` (m), `M` (`len` values, `n · m` for a valid
/// problem), then the result `[cost, pivots, k, support (k), mass (k), u (n),
/// v (m)]`: the plan's `k` non-zero entries as flat indices `i*m + j`
/// (increasing) and their values, then the dual potentials. The buffer
/// needs `n + m + len + 3 (n + m) + 1` slots.
#[derive(Clone, Debug, Default)]
pub struct EmdScratch {
    buf: Vec<f64>,
    solver: EmdSolver,
    failure: ScratchFailure,
}

/// Why the last [`EmdScratch::run`] failed, kept as data so that its message
/// can spell numbers the caller's way ([`EmdScratch::error_with`]).
#[derive(Clone, Debug, Default)]
enum ScratchFailure {
    #[default]
    None,
    Buffer {
        holds: usize,
        needs: usize,
    },
    Solver(Failure),
}

impl EmdScratch {
    /// An empty scratch (no buffer yet).
    pub const fn new() -> Self {
        Self {
            buf: Vec::new(),
            solver: EmdSolver::new(),
            failure: ScratchFailure::None,
        }
    }

    /// Make the buffer at least `len` slots long (`len = 0` releases it) and
    /// return its address, which stays valid until the buffer grows or is
    /// released. In wasm it is a byte offset into linear memory: the caller
    /// writes and reads the buffer through a view of that memory.
    pub fn reserve(&mut self, len: usize) -> usize {
        if len == 0 {
            self.buf = Vec::new();
        } else if self.buf.len() < len {
            self.buf.resize(len, 0.0);
        }
        self.buf.as_mut_ptr() as usize
    }

    /// The buffer, for callers that hold the scratch itself.
    pub fn buffer(&mut self) -> &mut [f64] {
        &mut self.buf
    }

    /// Solve the problem in the buffer and write the result after it.
    /// Returns `k` (the plan's number of non-zero entries); `-1` when an
    /// argument is out of range (a `RangeError` in JavaScript) and `-2` for
    /// a failure inside the solver or a buffer too small for the problem (an
    /// `Error`), with the message in [`Self::error`].
    pub fn run(&mut self, n: usize, m: usize, len: usize, max_pivots: usize) -> i32 {
        let start = n + m + len;
        let needs = start + 3 * (n + m) + 1;
        if self.buf.len() < needs {
            self.failure = ScratchFailure::Buffer {
                holds: self.buf.len(),
                needs,
            };
            return -2;
        }
        let (input, output) = self.buf.split_at_mut(start);
        let (a, rest) = input.split_at(n);
        let (b, cost) = rest.split_at(m);
        match self.solver.solve(a, b, cost, &EmdOptions { max_pivots }) {
            Ok(r) => {
                let k = r.support.len();
                output[..3].copy_from_slice(&[r.cost, r.pivots as f64, k as f64]);
                for (o, &e) in output[3..3 + k].iter_mut().zip(&r.support) {
                    *o = e as f64;
                }
                let tail = &mut output[3 + k..];
                tail[..k].copy_from_slice(&r.mass);
                tail[k..k + n].copy_from_slice(&r.u);
                tail[k + n..k + n + m].copy_from_slice(&r.v);
                k as i32
            }
            Err(e) => {
                let f = named(TRANSPORT)(e);
                let code = if f.is_argument() { -1 } else { -2 };
                self.failure = ScratchFailure::Solver(f);
                code
            }
        }
    }

    /// The message of the last failed [`Self::run`] (empty before any), with
    /// Rust's spelling of numbers.
    pub fn error(&self) -> String {
        self.error_with(|v| v.to_string())
    }

    /// [`Self::error`] with every floating-point value spelled by `num` (the
    /// wasm export passes JavaScript's `String(x)`; see
    /// [`OtError::message_with`]).
    pub fn error_with(&self, num: impl Fn(f64) -> String) -> String {
        match &self.failure {
            ScratchFailure::None => String::new(),
            ScratchFailure::Buffer { holds, needs } => {
                format!("emd scratch holds {holds} values, needs {needs}")
            }
            ScratchFailure::Solver(f) => f.message_with(num),
        }
    }
}

/// `emdVerify`: the LP-duality certificate of `plan`, `cost` (reported),
/// `u`, `v` for the problem `a`, `b`, `M` at `tol`
/// ([`ot_core::certificate`]). `Ok("")` when it holds, `Ok(reason)` naming
/// the first violated condition, `Err(message)` for a problem the
/// certificate cannot be checked against (a `RangeError`); numbers spelled
/// by `sp`.
pub fn emd_verify(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    plan: &[f64],
    reported: f64,
    u: &[f64],
    v: &[f64],
    tol: f64,
    sp: &impl Spelling,
) -> Result<String, String> {
    let claim = Claim {
        plan,
        cost: reported,
        u,
        v,
    };
    match certificate::verify(a, b, cost, claim, tol) {
        Ok(()) => Ok(String::new()),
        Err(Rejection::Violation(v)) => Ok(v.message_with(sp)),
        Err(Rejection::Problem(p)) => Err(p.message_with(sp)),
        // a kind of rejection added later: refused, with its message
        Err(r) => Err(r.message_with(sp)),
    }
}

/// `randomDirections` in pieces (its calling convention): [`Self::first`]
/// begins a stream and writes its first rows, then each [`Self::next`]
/// writes the next rows, into a buffer the caller copies out of wasm memory.
/// The buffer is reused, so a call allocates nothing once it has the size,
/// and wasm memory holds one piece, not the whole output. Both return the
/// buffer's address as a number, or −1 with the message in
/// [`Self::error_with`]: no `Result` crosses the boundary, which saves a
/// call's worth of glue on the small outputs most calls ask for.
#[derive(Clone, Debug, Default)]
pub struct DirectionsScratch {
    stream: Option<Directions>,
    buf: Vec<f64>,
    failure: Option<Failure>,
}

/// Buffers longer than this (f64 values, 512 KiB) are released by the next
/// [`DirectionsScratch::start`] rather than kept.
pub const DIRECTIONS_KEEP: usize = 1 << 16;

impl DirectionsScratch {
    /// An empty scratch (no stream, no buffer).
    pub const fn new() -> Self {
        Self {
            stream: None,
            buf: Vec::new(),
            failure: None,
        }
    }

    /// [`Self::start`] then [`Self::fill`]: the address as a number, −1 on
    /// failure.
    pub fn first(&mut self, d: usize, seed: f64, rows: usize) -> f64 {
        let r = self.start(d, seed).and_then(|()| self.fill(rows));
        self.address(r)
    }

    /// [`Self::fill`]: the address as a number, −1 on failure.
    pub fn next(&mut self, rows: usize) -> f64 {
        let r = self.fill(rows);
        self.address(r)
    }

    fn address(&mut self, r: Result<usize, Failure>) -> f64 {
        match r {
            Ok(address) => address as f64,
            Err(f) => {
                self.failure = Some(f);
                -1.0
            }
        }
    }

    /// The message of the last failed [`Self::first`] or [`Self::next`]
    /// (empty before any), numbers spelled by `num`; all are `RangeError`s.
    pub fn error_with(&self, num: impl Fn(f64) -> String) -> String {
        self.failure
            .as_ref()
            .map_or_else(String::new, |f| f.message_with(num))
    }

    /// Begin the stream of `d`-dimensional directions for `seed`, a safe
    /// integer (`|seed| ≤ 2⁵³ − 1`, folded modulo 2³² as JavaScript's
    /// `seed >>> 0`; see [`ot_core::directions::fold_seed`]).
    pub fn start(&mut self, d: usize, seed: f64) -> Result<(), Failure> {
        let fail = named(SAME);
        if !(seed.fract() == 0.0 && seed.abs() <= 9_007_199_254_740_991.0) {
            return Err(fail(OtError::InvalidParameter {
                name: "seed",
                value: seed,
                valid: "a safe integer",
            }));
        }
        // exact: seed is an integer of at most 53 bits
        self.stream = Some(Directions::new(d, seed as i64).map_err(fail)?);
        if self.buf.len() > DIRECTIONS_KEEP {
            self.buf = Vec::new();
        }
        Ok(())
    }

    /// Write the next `rows` directions (`rows · d` values) into the buffer
    /// and return its address (a byte offset in wasm memory), valid until the
    /// next call. An error before [`Self::start`] and when the buffer cannot
    /// be allocated.
    pub fn fill(&mut self, rows: usize) -> Result<usize, Failure> {
        let Some(stream) = self.stream.as_mut() else {
            return Err(named(SAME)(OtError::InvalidParameter {
                name: "rows",
                value: rows as f64,
                valid: "requested after the stream is started",
            }));
        };
        let len = rows.saturating_mul(stream.dimension());
        if self.buf.len() < len {
            // a RangeError rather than a trap when the piece cannot be held
            // (one direction of a huge d, in 32-bit wasm memory)
            if self.buf.try_reserve_exact(len - self.buf.len()).is_err() {
                return Err(named(SAME)(OtError::InvalidParameter {
                    name: "d",
                    value: stream.dimension() as f64,
                    valid: "small enough that one piece of directions fits in memory",
                }));
            }
            self.buf.resize(len, 0.0);
        }
        stream.fill(&mut self.buf[..len]);
        Ok(self.buf.as_ptr() as usize)
    }

    /// The buffer, for callers that hold the scratch itself.
    pub fn buffer(&self) -> &[f64] {
        &self.buf
    }
}

/// `W_p^p` on the line.
pub fn wasserstein_1d_solve(
    x: &[f64],
    y: &[f64],
    a: &[f64],
    b: &[f64],
    p: f64,
) -> Result<f64, Failure> {
    wasserstein_1d(x, y, a, b, p).map_err(named(SAME))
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
) -> Result<f64, Failure> {
    sliced_wasserstein(x, y, d, a, b, projections, p).map_err(named(SAME))
}

/// Unbalanced OT packed as `[cost, mass, iterations, converged, f..., g...]`.
pub fn unbalanced_solve(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    reg: f64,
    reg_m: f64,
    max_iter: usize,
    tol: f64,
    epsilon_scaling: f64,
) -> Result<Vec<f64>, Failure> {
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
    let r = sinkhorn_unbalanced(a, b, cost, &opts).map_err(named(UNBALANCED))?;
    let mut out = Vec::with_capacity(4 + r.f.len() + r.g.len());
    out.push(r.transport_cost);
    out.push(r.mass);
    out.push(r.iterations as f64);
    out.push(if r.converged { 1.0 } else { 0.0 });
    out.extend_from_slice(&r.f);
    out.extend_from_slice(&r.g);
    Ok(out)
}

/// Fixed-support barycenter packed as `[iterations, converged, change,
/// residual, barycenter...]` (`converged` is 1 only when both `change` and
/// `residual` met `tol`).
pub fn barycenter_detailed(
    hists: &[f64],
    n: usize,
    cost: &[f64],
    weights: &[f64],
    reg: f64,
    max_iter: usize,
    tol: f64,
    debiased: bool,
) -> Result<Vec<f64>, Failure> {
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
            overrelaxation: true,
        },
    )
    .map_err(named(TRANSPORT))?;
    let mut out = Vec::with_capacity(4 + r.barycenter.len());
    out.extend_from_slice(&[
        r.iterations as f64,
        f64::from(u8::from(r.converged)),
        r.change,
        r.residual,
    ]);
    out.extend_from_slice(&r.barycenter);
    Ok(out)
}

/// Entropic GW between `(C1, a)` and `(C2, b)` (POT's argument order),
/// packed as `[cost, iterations, converged, change, marginal_error,
/// plan...]`, with the inner budget and an initial coupling (empty: the
/// product start `a bᵀ / Σa`).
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
) -> Result<Vec<f64>, Failure> {
    let r = entropic_gromov_wasserstein(
        c1,
        a,
        c2,
        b,
        &GromovOptions {
            reg,
            max_iter,
            tol,
            inner_max_iter,
            mixed_precision: true,
            initial_plan: (!initial_plan.is_empty()).then(|| initial_plan.to_vec()),
        },
    )
    .map_err(named(GROMOV))?;
    let mut out = Vec::with_capacity(5 + r.plan.len());
    out.extend_from_slice(&[
        r.gw_dist,
        r.iterations as f64,
        f64::from(u8::from(r.converged)),
        r.change,
        r.marginal_error,
    ]);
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

/// Exact `W_order` between persistence diagrams `D` and `E` (flat `[b, d,
/// ...]`), packed as `[distance, i0, j0, ...]`.
pub fn persistence_wasserstein_solve(
    dgm1: &[f64],
    dgm2: &[f64],
    order: f64,
    internal_p: f64,
) -> Result<Vec<f64>, Failure> {
    wasserstein(dgm1, dgm2, order, internal_p)
        .map(pack_matching)
        .map_err(named(DIAGRAMS))
}

/// Exact bottleneck distance between persistence diagrams `D` and `E`,
/// packed as `[distance, i0, j0, ...]`.
pub fn persistence_bottleneck_solve(dgm1: &[f64], dgm2: &[f64]) -> Result<Vec<f64>, Failure> {
    bottleneck(dgm1, dgm2)
        .map(pack_matching)
        .map_err(named(DIAGRAMS))
}

/// `A · B` in f32 (`a` n×k, `b` k×m, row-major): `GpuMatmul`'s CPU path.
pub fn matmul_f32(a: &[f32], b: &[f32], n: usize, k: usize, m: usize) -> Result<Vec<f32>, Failure> {
    linalg::matmul_f32(a, b, n, k, m).map_err(named(SAME))
}
