//! Exact discrete optimal transport (the transportation problem) by the
//! primal **network simplex** method.
//!
//! ```text
//! min_P ⟨P, C⟩   s.t.  P 1 = a,  Pᵀ 1 = b,  P ≥ 0
//! ```
//!
//! is a min-cost flow on the complete bipartite graph `n × m` with supplies
//! `a` and demands `b`. We solve it with the primal network simplex of
//! Orlin (1997, *A polynomial time primal network simplex algorithm for
//! minimum cost flows*, Math. Prog. 78) in the form popularised for OT by
//! Bonneel, van de Panne, Paris, Heidrich (2011, *Displacement interpolation
//! using Lagrangian mass transport*, SIGGRAPH Asia): a spanning-tree basis
//! kept as parent / thread / reverse-thread / successor-count arrays
//! (Kennington & Helgason 1980, *Algorithms for Network Programming* Ch. 5)
//! and the **block search** pivot rule (Grigoriadis 1986).
//!
//! The tree-index bookkeeping follows the textbook scheme also used by the
//! LEMON graph library (Boost Software License 1.0 — permissive and
//! commercial-friendly); this file is an original Rust implementation, not a
//! translation, and has no external dependencies.
//!
//! No constant in the solver has the dimension of a cost: costs are only
//! compared with costs, sums of costs and their own rounding, so multiplying
//! every cost by `k` changes nothing but the rounding of `kC` (see the last
//! paragraph of **Certified pivots**).
//!
//! **Integer masses.** If every mass is a whole multiple `k·w` of the
//! smallest positive mass `w` (as computed in floating point) and the two
//! totals of the `k` agree and stay below `2⁵²`, the integers are those `k`:
//! uniform masses become 1 each and the plan holds exactly the given masses.
//! Otherwise the masses are multiplied by the power of two `2^K` that puts
//! `Σa · 2^K` in `[2⁵¹, 2⁵²)` and rounded to integers; the side with the
//! larger integer total gives up the difference from its largest mass, so the
//! totals agree exactly, and each mass moves by at most `2⁻⁵² Σa` (one mass by
//! a few such units more). Every flow is then a sum or difference of integers
//! below `2⁵³`, which `f64` holds exactly. Rows and columns whose integer
//! mass is 0 take no flow and are never priced; their returned potentials
//! are the largest that keep their dual constraints.
//!
//! **Feasible start, no big-M.** Rows are taken in order, each sending its
//! mass to the cheapest columns with demand left (ties to the lower index).
//! Every allocation exhausts its row or its column, so the arcs form a
//! forest, each tree balanced. (Diagram matching starts instead from every
//! point sent to the other side's diagonal: two trees.) An artificial root
//! joins every tree through one artificial arc `u → root` of cost 0 and flow
//! 0, so the potentials of separate trees are anchored separately and stay
//! of the size of the costs inside them. A cycle through the root passes one
//! artificial arc against its direction, which carries no flow, so such
//! pivots are degenerate and no flow ever reaches an artificial arc; they are
//! never priced.
//!
//! **Pricing.** The block search scans arcs in row-major order. Each block
//! is split into contiguous row segments; a segment's minimum reduced cost
//! `C_ij + π_i − π_j` is a branch-free lane-wise min (it vectorises), and the
//! arc attaining it is searched for only when the segment improves on the
//! block's best so far. Tree arcs and arcs never priced read `+∞` from a
//! pricing copy of the costs.
//!
//! **Certified pivots.** The potentials `π` are updated incrementally and
//! only guide the search. A candidate enters only if its reduced cost, summed
//! over its cycle in the tree (the arc's cost, then the costs on the two tree
//! paths to their meeting point, accumulated with error-free sums), is
//! certainly negative: below `−L² 2⁻¹⁰⁵` times the sum of the absolute costs
//! on the cycle (`L` arcs), which bounds the error of that sum beyond `2⁻⁵³`
//! of its value. Otherwise it is set aside until the next full pass. Large
//! potentials cannot hide an improvement this way: the sum never forms them.
//! When a pass finds no candidate, a full pass recomputes the potentials from
//! the tree in double-double arithmetic, takes every arc whose reduced cost
//! is not certainly non-negative (`C + π_i − π_j < 2⁻⁵¹ (|C| + |π_i| + |π_j|)`
//! plus twice the error bound of the recomputed potentials), sums its cycle
//! and pivots on those certified; the solve ends when such a pass pivots on
//! nothing. A full pass that does pivot shows that the plain potentials
//! missed improvements (they are then far larger than the costs they
//! separate, as when mass must cross between clusters 10⁶ apart at `q = 3`);
//! from then on the search keeps the potentials in double-double and prices
//! `C + (π_i − π_j) + (lo_i − lo_j)`, where close high parts cancel exactly.
//! When the solve ends, no arc's exact reduced cost is below `−L² 2⁻¹⁰⁵`
//! times the absolute costs on its cycle: the plan is optimal for the given
//! costs to that precision, at every scale. Scaling the costs by `k` (all of `kC`
//! normal) keeps the plan when it is the unique optimum; where `C` has
//! several optimal plans, the rounding of `kC` can make one of them strictly
//! better, and that one is returned.
//!
//! **Termination** (Cunningham 1976, *A network simplex method*, Math. Prog.
//! 11; Ahuja, Magnanti, Orlin 1993, *Network Flows* §11.5). Every basis is a
//! strongly feasible tree: each tree arc with zero flow points to the root.
//! The start is one (its real arcs carry positive flow, its artificial arcs
//! point to the root), and the leaving arc is the last blocking arc met when
//! the cycle is traversed in the direction of the flow change from its apex
//! ([`NetworkSimplex::find_leaving_arc`]), which keeps it one. Flows are
//! exact integers, so this holds exactly, and every entering arc has a
//! negative reduced cost. A non-degenerate pivot lowers the cost by `δ |rc|`.
//! A degenerate pivot only blocks at a zero-flow arc, which points to the
//! root and so lies between the apex and the entering arc's source; the
//! subtree below it, which holds that source, moves under the entering arc's
//! target, and each of its potentials rises by `|rc|` (the root's is fixed),
//! so `Σ_u π_u`, a function of the tree, rises. So `(cost, −Σπ)` falls
//! lexicographically at every pivot, no tree repeats, and there are finitely
//! many trees. Arcs are set aside only until the next full pass, and a full
//! pass that pivots on nothing ends the solve. No pivot cap is involved
//! (`max_pivots` only guards against a defect, with an error).
//!
//! Optimality is certified in tests through LP duality ([`verify`]).
//!
//! Complexity: empirically `O((n+m) · nm)` pivots in the worst case, typically
//! far fewer; fine for `n, m ≲ 5·10³` in the browser (dense arc list of `nm`).

use crate::util::{check_balanced, check_cost, check_weights};
use crate::OtError;

/// Options for the exact solver.
#[derive(Clone, Debug, Default)]
pub struct EmdOptions {
    /// Maximum number of simplex pivots (0 = automatic: `100 · (n+m) · max(n,m)`),
    /// a guard against a defect: reaching it returns `OtError::IterationLimit`.
    pub max_pivots: usize,
}

/// Exact OT solution.
#[derive(Clone, Debug)]
pub struct EmdResult {
    /// Dense optimal plan `P` (n×m, row-major). Has at most `n + m − 1` non-zeros.
    /// Its marginals are the given masses when every mass is a whole multiple
    /// of the smallest positive one (uniform masses), else within `2⁻⁵² Σa`
    /// of them (see the module notes on integer masses).
    pub plan: Vec<f64>,
    /// Optimal cost `⟨P, C⟩`.
    pub cost: f64,
    /// Dual potential on sources (length n).
    pub u: Vec<f64>,
    /// Dual potential on targets (length m).
    pub v: Vec<f64>,
    /// Number of pivots performed (0 when the assignment search solved the
    /// problem, see [`emd`]).
    pub pivots: usize,
}

/// Exact OT solution with the plan given by its non-zero entries
/// ([`emd_sparse`]).
#[derive(Clone, Debug)]
pub struct EmdSparse {
    /// Flat indices `i*m + j` of the plan's non-zero entries, increasing; at
    /// most `n + m − 1` of them.
    pub support: Vec<usize>,
    /// The plan's entries at `support` (marginals as for [`EmdResult::plan`]).
    pub mass: Vec<f64>,
    /// Optimal cost `⟨P, C⟩`.
    pub cost: f64,
    /// Dual potential on sources (length n).
    pub u: Vec<f64>,
    /// Dual potential on targets (length m).
    pub v: Vec<f64>,
    /// Number of pivots performed.
    pub pivots: usize,
}

impl From<EmdSparse> for EmdResult {
    /// The dense `n × m` plan (`n = u.len()`, `m = v.len()`).
    fn from(s: EmdSparse) -> Self {
        let mut plan = vec![0.0; s.u.len() * s.v.len()];
        for (&e, &p) in s.support.iter().zip(&s.mass) {
            plan[e] = p;
        }
        EmdResult {
            plan,
            cost: s.cost,
            u: s.u,
            v: s.v,
            pivots: s.pivots,
        }
    }
}

const STATE_TREE: i8 = 0;
const STATE_LOWER: i8 = 1;
const DIR_UP: i8 = 1; // pred arc is (u → parent)
const DIR_DOWN: i8 = -1; // pred arc is (parent → u)
const NONE: usize = usize::MAX;
/// `2⁻¹⁰⁵`: the scale of the rounding of a double-double sum.
const EPS2: f64 = 1.0 / (1u128 << 105) as f64;

/// Solve exact OT between `a` (n) and `b` (m) for cost `C` (n×m).
///
/// `b` is rescaled to the mass of `a` if they differ within `MASS_TOL`;
/// larger mismatches are an error (use the unbalanced module instead).
/// Square problems up to `n = 64` whose masses are all equal (assignments)
/// are first solved by shortest augmenting paths and returned when the
/// simplex's optimality test holds for the result (`pivots` is then 0); the
/// others, and any that test rejects, go to the network simplex.
pub fn emd(a: &[f64], b: &[f64], cost: &[f64], opts: &EmdOptions) -> Result<EmdResult, OtError> {
    emd_sparse(a, b, cost, opts).map(EmdResult::from)
}

/// [`emd`] with the plan given by its non-zero entries, which is all the
/// solvers produce: no `n × m` array is built.
pub fn emd_sparse(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    opts: &EmdOptions,
) -> Result<EmdSparse, OtError> {
    let n = a.len();
    let m = b.len();
    let sa = check_weights(a, "a")?;
    let sb = check_weights(b, "b")?;
    check_balanced(sa, sb)?;
    check_cost(cost, n, m)?;
    let scale = sa / sb;
    let w = a[0];
    if n == m
        && n <= ASSIGNMENT_MAX
        && w > 0.0
        && a.iter().all(|&x| x == w)
        && b.iter().all(|&x| x * scale == w)
    {
        if let Some(r) = assignment(n, cost, w) {
            return Ok(r);
        }
    }
    let b_scaled: Vec<f64> = b.iter().map(|&x| x * scale).collect();
    let mut ns = NetworkSimplex::new(n, m, cost, opts);
    ns.init(a, &b_scaled);
    ns.solve()?;
    Ok(ns.extract())
}

/// Largest `n` for which square problems with equal masses try
/// [`assignment`] first (above it the simplex is faster on point clouds).
const ASSIGNMENT_MAX: usize = 64;
/// The screen's relative bound (see [`assignment`]).
const REL: f64 = 1.0 / (1u64 << 50) as f64;

/// Square problems with every mass `w`: an assignment found by shortest
/// augmenting paths ([`assignment_search`]), returned only if the simplex's
/// own optimality test holds for it; otherwise `None`, and the simplex
/// solves the problem.
///
/// The basis is the `n` pairs `(i, x_i)`, each a tree anchored at its row by
/// an artificial arc of cost `u_i`: the row's potential is `u_i`, the
/// column's `v'_j = C_{y_j j} − u_{y_j}` (`y_j` the row of column `j`), held
/// exactly as a double-double `hi_j + lo_j`, and every pair has reduced cost
/// exactly 0. The reduced cost of any other arc, `C_ij − u_i + u_{y_j} −
/// C_{y_j j}`, is its cycle sum. Every arc is screened first: `C_ij − u_i −
/// hi_j − (2⁻⁵⁰ (M_i + |u_i| + |hi_j|) + |lo_j|) ≥ 0`, with `M_i` the largest
/// `|C_ij|` of the row, makes that difference a lower bound on its slack.
/// The arcs it leaves are summed with error-free sums and pass unless
/// certainly negative (below `−16 · 2⁻¹⁰⁵` times the sum of their absolute
/// terms), the rule the simplex ends with. The search's prices are rounded,
/// so `u_i = C_{i x_i} − v_{x_i}` can leave an arc that is tight in exact
/// arithmetic a few units in the last place negative: such an arc lowers
/// `u_i` to just below the value that makes it tight, which raises
/// `v'_{x_i}` by as much, and the arcs the screen left in that column are
/// summed again (Bellman–Ford with a queue of columns). A column whose
/// potential rose by more than half the least slack the screen certified in
/// it is screened again. An assignment that is not optimal, or prices too
/// coarse for the costs they separate (much larger than those costs),
/// exhausts the `4n + 8` corrections allowed. No tolerance has the dimension
/// of a cost.
fn assignment(n: usize, c: &[f64], w: f64) -> Option<EmdSparse> {
    // x_i: column of row i; y_j: row of column j; then the search's column
    // order and tree, reused as the queue of columns and its flags
    let mut idx = vec![0usize; 4 * n];
    let (x, rest) = idx.split_at_mut(n);
    let (y, rest) = rest.split_at_mut(n);
    let (queue, queued) = rest.split_at_mut(n);
    // per column: price and distance, then hi and lo
    let mut col = vec![[0.0; 2]; n];
    assignment_search(n, c, x, y, &mut col, queue, queued);
    let mut u: Vec<f64> = (0..n).map(|i| c[i * n + x[i]] - col[x[i]][0]).collect();
    // per column: hi, REL |hi| + |lo|, the rise allowed, the rise so far;
    // per row: M_i; and one row of slacks
    let mut fl = vec![0.0; 6 * n];
    let (hi, rest) = fl.split_at_mut(n);
    let (part, rest) = rest.split_at_mut(n);
    let (margin, rest) = rest.split_at_mut(n);
    let (rise, rest) = rest.split_at_mut(n);
    let (row_max, slack) = rest.split_at_mut(n);
    for j in 0..n {
        let i = y[j];
        let (h, l) = two_sum(c[i * n + j], -u[i]);
        col[j] = [h, l];
        hi[j] = h;
        part[j] = REL * h.abs() + l.abs();
    }
    // margin_j: half the least slack the screen certified in column j
    margin.fill(f64::INFINITY);
    let mut doubtful = Vec::with_capacity(2 * n);
    for i in 0..n {
        let row = &c[i * n..(i + 1) * n];
        row_max[i] = abs_max(row);
        let (ui, xi) = (u[i], x[i]);
        let base = REL * (row_max[i] + ui.abs());
        // branch-free (it vectorises); comparisons, not f64::min, whose NaN
        // rules differ from wasm's f64.min
        for j in 0..n {
            let s = (row[j] - ui - hi[j]) - (base + part[j]);
            slack[j] = s;
            let half = if s >= 0.0 { 0.5 * s } else { f64::INFINITY };
            margin[j] = if half < margin[j] { half } else { margin[j] };
        }
        for j in 0..n {
            if slack[j] < 0.0 && j != xi {
                doubtful.push(i * n + j);
            }
        }
    }
    let mut budget = 4 * n + 8;
    loop {
        // the doubtful arcs by column
        let mut start = vec![0usize; n + 1];
        for &e in &doubtful {
            start[e % n + 1] += 1;
        }
        for j in 0..n {
            start[j + 1] += start[j];
        }
        let mut rows = vec![0usize; doubtful.len()];
        let mut fill = start.clone();
        for &e in &doubtful {
            rows[fill[e % n]] = e / n;
            fill[e % n] += 1;
        }
        // Bellman–Ford: every column with doubtful arcs, then the columns whose potential rose
        let (mut head, mut len) = (0, 0);
        for j in 0..n {
            queued[j] = usize::from(start[j] < start[j + 1]);
            if queued[j] == 1 {
                queue[len] = j;
                len += 1;
            }
        }
        while len > 0 {
            let j = queue[head];
            (head, len) = ((head + 1) % n, len - 1);
            queued[j] = 0;
            let k = y[j];
            let ckj = c[k * n + j];
            for &i in &rows[start[j]..start[j + 1]] {
                let (s, abs) = sum4([c[i * n + j], -u[i], u[k], -ckj]);
                if s < -16.0 * EPS2 * abs {
                    let low = down(u[i] + s);
                    if budget == 0 || !low.is_finite() {
                        return None;
                    }
                    budget -= 1;
                    let xi = x[i];
                    rise[xi] += u[i] - low;
                    u[i] = low;
                    let (h, l) = two_sum(c[i * n + xi], -low);
                    col[xi] = [h, l];
                    part[xi] = REL * h.abs() + l.abs();
                    if queued[xi] == 0 && start[xi] < start[xi + 1] {
                        queued[xi] = 1;
                        queue[(head + len) % n] = xi;
                        len += 1;
                    }
                }
            }
        }
        // columns whose potential rose past their margin are screened again
        let mut again = false;
        for j in 0..n {
            if rise[j] <= margin[j] {
                continue;
            }
            again = true;
            (rise[j], margin[j]) = (0.0, f64::INFINITY);
            let k = y[j];
            for m in (0..n).filter(|&m| m != k) {
                let base = REL * (row_max[m] + u[m].abs());
                let slack = (c[m * n + j] - u[m] - col[j][0]) - (base + part[j]);
                if slack >= 0.0 {
                    if 0.5 * slack < margin[j] {
                        margin[j] = 0.5 * slack;
                    }
                } else {
                    doubtful.push(m * n + j);
                }
            }
        }
        if !again {
            break;
        }
    }
    let support: Vec<usize> = (0..n).map(|i| i * n + x[i]).collect();
    let cost = support.iter().fold(0.0, |t, &e| t + w * c[e]);
    Some(EmdSparse {
        support,
        mass: vec![w; n],
        cost,
        u,
        v: col.iter().map(|&[h, _]| h).collect(),
        pivots: 0,
    })
}

/// The search of [`assignment`] (Jonker & Volgenant 1987, *A shortest
/// augmenting path algorithm for dense and sparse linear assignment
/// problems*, Computing 38): column reduction (each column's price `v_j` is
/// its smallest cost, which its row takes if free), then, from each row left
/// free, Dijkstra over the columns with the reduced costs `C_ij − v_j` until
/// a free column is the closest, keeping the closest unscanned column during
/// each relaxation (ties to a free one); the prices of the scanned columns
/// rise by their distance below the path's, and the assignment flips along
/// the path. Comparisons and differences of costs only. `col[j]` holds the
/// price and the distance of column `j`; `order` the columns, scanned first;
/// `pred` the search tree.
fn assignment_search(
    n: usize,
    c: &[f64],
    x: &mut [usize],
    y: &mut [usize],
    col: &mut [[f64; 2]],
    order: &mut [usize],
    pred: &mut [usize],
) {
    for (cj, &q) in col.iter_mut().zip(&c[..n]) {
        cj[0] = q;
    }
    y.fill(0);
    for i in 1..n {
        let row = &c[i * n..(i + 1) * n];
        for j in 0..n {
            if row[j] < col[j][0] {
                col[j][0] = row[j];
                y[j] = i;
            }
        }
    }
    x.fill(NONE);
    for j in 0..n {
        let i = y[j];
        if x[i] == NONE {
            x[i] = j;
        } else {
            y[j] = NONE;
        }
    }
    for f in 0..n {
        if x[f] != NONE {
            continue;
        }
        let row = &c[f * n..(f + 1) * n];
        let (mut p, mut mu) = (0, f64::INFINITY);
        for j in 0..n {
            let dj = row[j] - col[j][0];
            col[j][1] = dj;
            pred[j] = f;
            order[j] = j;
            if dj < mu || (dj == mu && y[j] == NONE && y[p] != NONE) {
                (p, mu) = (j, dj);
            }
        }
        // order[..scanned] are scanned; order[p] is the closest of the others
        let mut scanned = 0;
        let end = loop {
            let j1 = order[p];
            order.swap(p, scanned);
            scanned += 1;
            if y[j1] == NONE {
                break j1;
            }
            let i = y[j1];
            let ri = &c[i * n..(i + 1) * n];
            let h = ri[j1] - col[j1][0] - mu;
            let (mut best, mut bp) = (f64::INFINITY, scanned);
            for k in scanned..n {
                let j = order[k];
                let cj = &mut col[j];
                let dj = ri[j] - cj[0] - h;
                let mut dk = cj[1];
                if dj < dk {
                    dk = dj;
                    cj[1] = dj;
                    pred[j] = i;
                }
                if dk < best || (dk == best && y[j] == NONE && y[order[bp]] != NONE) {
                    (best, bp) = (dk, k);
                }
            }
            (p, mu) = (bp, best);
        };
        for &j in &order[..scanned] {
            col[j][0] += col[j][1] - mu;
        }
        let mut j = end;
        loop {
            let i = pred[j];
            y[j] = i;
            let next = x[i];
            x[i] = j;
            if i == f {
                break;
            }
            j = next;
        }
    }
}

/// Exact optimal matching with the diagonal as one extra node on each side
/// (persistence-diagram transport): `cost` is `(n+1)×(m+1)`, rows `0..n` and
/// columns `0..m` are points with unit mass, row `n` is a diagonal source of
/// supply `m`, column `m` a diagonal sink of demand `n`, and `C[n][m] = 0`.
///
/// The simplex starts from every point sent to the other side's diagonal
/// (two trees under the root), and arcs with `C_ij ≥ C_im + C_nj` are never
/// priced: rerouting such a pair through the two diagonals costs no more and
/// is always feasible (the diagonal–diagonal arc carries one unit per matched
/// pair), so some optimum avoids them.
pub(crate) fn diagonal_matching(n: usize, m: usize, cost: &[f64]) -> Result<EmdSparse, OtError> {
    let (rows, cols) = (n + 1, m + 1);
    let mut a = vec![1.0; rows];
    a[n] = m as f64;
    let mut b = vec![1.0; cols];
    b[m] = n as f64;
    let mut ns = NetworkSimplex::new(rows, cols, cost, &EmdOptions::default());
    for i in 0..n {
        let ci = cost[i * cols + m];
        for j in 0..m {
            if cost[i * cols + j] >= ci + cost[n * cols + j] {
                ns.price[i * cols + j] = f64::INFINITY;
            }
        }
    }
    ns.init_diagonal(&a, &b);
    ns.solve()?;
    Ok(ns.extract())
}

/// Network simplex on the complete bipartite transportation graph.
///
/// Nodes: sources `0..n`, targets `n..n+m`, artificial root `n+m`.
/// Arcs: real arcs `e = i*m + j` for `(i → j)`, then `n+m` artificial arcs
/// `u → root` of cost 0 (arc `n·m + u`).
struct NetworkSimplex<'a> {
    n: usize,
    m: usize,
    node_num: usize,
    arc_num: usize, // real arcs
    root: usize,
    cost: &'a [f64],
    max_pivots: usize,

    /// Flow per arc (real, then artificial): integers, the masses times `2^K`.
    flow: Vec<f64>,
    state: Vec<i8>,
    /// Pricing copy of the real arc costs: `C_e` for arcs at their lower
    /// bound, `+∞` for tree arcs, for arcs set aside until the next full
    /// pass and for arcs never priced.
    price: Vec<f64>,
    /// What one unit of flow is.
    unit: Unit,
    /// Node has a positive integer mass.
    active: Vec<bool>,

    // per-node spanning-tree structure
    /// Potentials `π` (incremental in the search; fresh after [`Self::refresh_potentials`]).
    pi: Vec<f64>,
    /// Low parts of the double-double potentials: fresh after
    /// [`Self::refresh_potentials`], kept up to date in accurate mode.
    pi_lo: Vec<f64>,
    /// Accurate mode: the search prices with double-double potentials. Set
    /// when a full pass pivots, i.e. when the plain potentials missed
    /// improvements (potentials far larger than the costs they separate).
    accurate: bool,
    parent: Vec<usize>,
    pred: Vec<usize>, // arc to parent
    pred_dir: Vec<i8>,
    thread: Vec<usize>,
    rev_thread: Vec<usize>,
    succ_num: Vec<usize>,
    last_succ: Vec<usize>,
    dirty_revs: Vec<usize>,

    // pricing state
    block_size: usize,
    next_arc: usize,
    /// Candidates whose cycle sum was not certified, priced again at the next full pass.
    set_aside: Vec<usize>,

    // pivot state
    in_arc: usize,
    join: usize,
    u_in: usize,
    v_in: usize,
    u_out: usize,
    delta: f64,
    pivots: usize,
}

impl<'a> NetworkSimplex<'a> {
    fn new(n: usize, m: usize, cost: &'a [f64], opts: &EmdOptions) -> Self {
        let node_num = n + m;
        let arc_num = n * m;
        let all_arcs = arc_num + node_num;
        let max_pivots = if opts.max_pivots == 0 {
            100usize
                .saturating_mul(node_num)
                .saturating_mul(n.max(m))
                .max(1000)
        } else {
            opts.max_pivots
        };
        let block_size = ((arc_num as f64).sqrt() as usize).max(10);
        Self {
            n,
            m,
            node_num,
            arc_num,
            root: node_num,
            cost,
            max_pivots,
            flow: vec![0.0; all_arcs],
            state: vec![STATE_LOWER; all_arcs],
            price: cost.to_vec(),
            unit: Unit::Pow2(0),
            active: vec![false; node_num],
            pi: vec![0.0; node_num + 1],
            pi_lo: vec![0.0; node_num + 1],
            accurate: false,
            parent: vec![NONE; node_num + 1],
            pred: vec![NONE; node_num + 1],
            pred_dir: vec![0; node_num + 1],
            thread: vec![0; node_num + 1],
            rev_thread: vec![0; node_num + 1],
            succ_num: vec![0; node_num + 1],
            last_succ: vec![0; node_num + 1],
            dirty_revs: Vec::new(),
            block_size,
            next_arc: 0,
            set_aside: Vec::new(),
            in_arc: NONE,
            join: NONE,
            u_in: NONE,
            v_in: NONE,
            u_out: NONE,
            delta: 0.0,
            pivots: 0,
        }
    }

    /// Integer masses (see the module notes), the greedy forest and its tree.
    fn init(&mut self, a: &[f64], b: &[f64]) {
        let (n, m) = (self.n, self.m);
        let (qa, mut qb) = self.masses(a, b);
        // Greedy allocation: each row to its cheapest columns with demand left.
        let mut closed: Vec<f64> = qb
            .iter()
            .map(|&q| if q > 0.0 { 0.0 } else { f64::INFINITY })
            .collect();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); self.node_num];
        for i in 0..n {
            let mut rem = qa[i];
            while rem > 0.0 {
                let j = cheapest(&self.price[i * m..(i + 1) * m], &closed);
                let x = rem.min(qb[j]);
                let e = i * m + j;
                self.flow[e] = x;
                adj[i].push(e);
                adj[n + j].push(e);
                rem -= x;
                qb[j] -= x;
                if qb[j] == 0.0 {
                    closed[j] = f64::INFINITY;
                }
            }
        }
        self.build_tree(&adj);
    }

    /// The diagram start: every point to the other side's diagonal.
    fn init_diagonal(&mut self, a: &[f64], b: &[f64]) {
        let (n, m) = (self.n, self.m);
        let (qa, qb) = self.masses(a, b);
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); self.node_num];
        let mut put = |s: &mut Self, i: usize, j: usize, x: f64| {
            let e = i * m + j;
            s.flow[e] = x;
            adj[i].push(e);
            adj[n + j].push(e);
        };
        for i in 0..n - 1 {
            put(self, i, m - 1, qa[i]);
        }
        for j in 0..m - 1 {
            put(self, n - 1, j, qb[j]);
        }
        self.build_tree(&adj);
    }

    /// Integer masses; rows and columns without mass are never priced.
    fn masses(&mut self, a: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (n, m) = (self.n, self.m);
        let (unit, qa, qb) = integer_masses(a, b);
        self.unit = unit;
        for i in 0..n {
            self.active[i] = qa[i] > 0.0;
            if !self.active[i] {
                self.price[i * m..(i + 1) * m].fill(f64::INFINITY);
            }
        }
        for j in 0..m {
            self.active[n + j] = qb[j] > 0.0;
            if !self.active[n + j] {
                for i in 0..n {
                    self.price[i * m + j] = f64::INFINITY;
                }
            }
        }
        (qa, qb)
    }

    /// The tree of the greedy forest: each tree (in order of its first node)
    /// hangs from the root by its first node's artificial arc; preorder by
    /// depth-first search, then `succ_num`, `last_succ` and the potentials.
    fn build_tree(&mut self, adj: &[Vec<usize>]) {
        let (n, m, root) = (self.n, self.m, self.root);
        let mut seen = vec![false; self.node_num];
        let mut order = Vec::with_capacity(self.node_num + 1);
        order.push(root);
        let mut stack = Vec::new();
        for s in 0..self.node_num {
            if seen[s] {
                continue;
            }
            seen[s] = true;
            let e = self.arc_num + s;
            self.set_tree_arc(s, root, e, DIR_UP);
            stack.push(s);
            while let Some(u) = stack.pop() {
                order.push(u);
                for &e in adj[u].iter().rev() {
                    let (w, dir) = if u < n {
                        (n + e % m, DIR_DOWN)
                    } else {
                        (e / m, DIR_UP)
                    };
                    if !seen[w] {
                        seen[w] = true;
                        self.set_tree_arc(w, u, e, dir);
                        stack.push(w);
                    }
                }
            }
        }
        for k in 0..order.len() {
            let (u, w) = (order[k], order[(k + 1) % order.len()]);
            self.thread[u] = w;
            self.rev_thread[w] = u;
        }
        self.succ_num.fill(1);
        for &u in order[1..].iter().rev() {
            let p = self.parent[u];
            self.succ_num[p] += self.succ_num[u];
        }
        let mut pos = vec![0; self.node_num + 1];
        for (k, &u) in order.iter().enumerate() {
            pos[u] = k;
        }
        for &u in &order {
            self.last_succ[u] = order[pos[u] + self.succ_num[u] - 1];
        }
        self.parent[root] = NONE;
        self.pred[root] = NONE;
        self.refresh_potentials();
    }

    fn set_tree_arc(&mut self, u: usize, parent: usize, e: usize, dir: i8) {
        self.parent[u] = parent;
        self.pred[u] = e;
        self.pred_dir[u] = dir;
        self.state[e] = STATE_TREE;
        if e < self.arc_num {
            self.price[e] = f64::INFINITY;
        }
    }

    /// Recompute every potential from the tree, down the thread (a preorder,
    /// so a parent comes before its children): `π_u = π_parent − dir_u ·
    /// C(pred_u)` in double-double arithmetic, which drops the drift of the
    /// incremental updates. Returns a bound on the distance of every `π_u`
    /// (high plus low part) from the exact sum over its tree path: each step
    /// adds at most `2⁻¹⁰⁵ (|π_parent| + |π_u|)`.
    fn refresh_potentials(&mut self) -> f64 {
        let root = self.root;
        self.pi[root] = 0.0;
        self.pi_lo[root] = 0.0;
        let (mut err, mut bound) = (vec![0.0; self.node_num + 1], 0.0_f64);
        let mut u = self.thread[root];
        while u != root {
            let p = self.parent[u];
            let x = -(self.pred_dir[u] as f64) * self.arc_cost(self.pred[u]);
            let (s, t) = two_sum(self.pi[p], x);
            let (hi, lo) = two_sum(s, self.pi_lo[p] + t);
            self.pi[u] = hi;
            self.pi_lo[u] = lo;
            err[u] = err[p] + EPS2 * (self.pi[p].abs() + hi.abs());
            bound = bound.max(err[u]);
            u = self.thread[u];
        }
        bound
    }

    #[inline]
    fn arc_cost(&self, e: usize) -> f64 {
        if e < self.arc_num {
            self.cost[e]
        } else {
            0.0
        }
    }

    #[inline]
    fn arc_source(&self, e: usize) -> usize {
        if e < self.arc_num {
            e / self.m
        } else {
            e - self.arc_num
        }
    }

    #[inline]
    fn arc_target(&self, e: usize) -> usize {
        if e < self.arc_num {
            self.n + e % self.m
        } else {
            self.root
        }
    }

    /// Solve: block-search passes with certified pivots; when a pass finds no
    /// candidate, a full pass with fresh potentials; stop when that pivots on
    /// nothing.
    fn solve(&mut self) -> Result<(), OtError> {
        loop {
            while self.find_entering_arc() {
                if self.certify() {
                    self.pivot()?;
                } else {
                    self.price[self.in_arc] = f64::INFINITY;
                    self.set_aside.push(self.in_arc);
                }
            }
            if !self.full_pass()? {
                return Ok(());
            }
        }
    }

    /// Block search over the real arcs: the first arc, in scan order from
    /// `next_arc`, attaining the most negative reduced cost of the first block
    /// that holds a negative one (with double-double potentials in accurate
    /// mode).
    fn find_entering_arc(&mut self) -> bool {
        let m = self.m;
        let n = self.n;
        let total = self.arc_num;
        let mut min = 0.0;
        let mut found = NONE;
        let mut cnt = self.block_size;
        let mut e = self.next_arc;
        let mut scanned = 0;
        while scanned < total {
            // the segment [e, e + len) stays inside row i, inside the block,
            // and inside this full cycle over the arcs
            let i = e / m;
            let j0 = e - i * m;
            let len = (m - j0).min(cnt).min(total - scanned);
            let pi_i = self.pi[i];
            let price = &self.price[e..e + len];
            let pit = &self.pi[n + j0..n + j0 + len];
            if self.accurate {
                let (lo_i, plo) = (self.pi_lo[i], &self.pi_lo[n + j0..n + j0 + len]);
                let seg = segment_min_dd(price, pi_i, lo_i, pit, plo);
                if seg < min {
                    // same expression as segment_min_dd, so == finds the first arc attaining it
                    let k = (0..len)
                        .position(|k| price[k] + (pi_i - pit[k]) + (lo_i - plo[k]) == seg)
                        .unwrap_or(0);
                    found = e + k;
                    min = seg;
                }
            } else {
                let seg = segment_min(price, pi_i, pit);
                if seg < min {
                    // same expression as segment_min, so == finds the first arc attaining it
                    let k = price
                        .iter()
                        .zip(pit)
                        .position(|(&c, &p)| c + pi_i - p == seg)
                        .unwrap_or(0);
                    found = e + k;
                    min = seg;
                }
            }
            e += len;
            scanned += len;
            cnt -= len;
            if e == total {
                e = 0;
            }
            if cnt == 0 {
                if found != NONE {
                    break;
                }
                cnt = self.block_size;
            }
        }
        if found == NONE {
            return false;
        }
        self.in_arc = found;
        self.next_arc = e;
        true
    }

    /// Sum the entering arc's reduced cost over its cycle: its cost, then
    /// `−dir_w · C(pred_w)` up the source's tree path and `+dir_w · C(pred_w)`
    /// up the target's, to the node where they meet (`join`), accumulated
    /// with error-free sums (`hi + lo`). With `L` terms, the computed sum is
    /// within `2⁻⁵³ |sum| + L² 2⁻¹⁰⁶ Σ|C|` of the exact one, so it is
    /// certainly negative when below `−L² 2⁻¹⁰⁵ Σ|C|`; that is the test.
    fn certify(&mut self) -> bool {
        let e = self.in_arc;
        let mut u = self.arc_source(e);
        let mut v = self.arc_target(e);
        let c = self.cost[e];
        let (mut hi, mut lo, mut abs, mut len) = (c, 0.0, c.abs(), 1.0);
        while u != v {
            let (w, sign) = if self.succ_num[u] < self.succ_num[v] {
                (u, -1.0)
            } else {
                (v, 1.0)
            };
            let x = self.arc_cost(self.pred[w]);
            let (s, t) = two_sum(hi, sign * (self.pred_dir[w] as f64) * x);
            hi = s;
            lo += t;
            abs += x.abs();
            len += 1.0;
            if w == u {
                u = self.parent[u];
            } else {
                v = self.parent[v];
            }
        }
        self.join = u;
        hi + lo < -(len * len * EPS2) * abs
    }

    /// The final check: arcs set aside are priced again, the potentials are
    /// recomputed, and every arc whose value is not certainly non-negative
    /// (`C + π_i − π_j < 2⁻⁵¹ (|C| + |π_i| + |π_j|) + 2·bound`, which covers
    /// the rounding of the high parts, the low parts and the bound of
    /// [`Self::refresh_potentials`]) has its cycle summed; each one certified
    /// is pivoted in. Returns whether any was.
    fn full_pass(&mut self) -> Result<bool, OtError> {
        for &e in &self.set_aside {
            self.price[e] = self.cost[e];
        }
        self.set_aside.clear();
        let slack = 2.0 * self.refresh_potentials();
        let (n, m) = (self.n, self.m);
        let rel = 1.0 / (1u64 << 51) as f64;
        let mut cands = Vec::new();
        for i in 0..n {
            let pi_i = self.pi[i];
            for j in 0..m {
                let (c, pj) = (self.price[i * m + j], self.pi[n + j]);
                if c + pi_i - pj < rel * (c.abs() + pi_i.abs() + pj.abs()) + slack {
                    cands.push(i * m + j);
                }
            }
        }
        let mut pivoted = false;
        for e in cands {
            self.in_arc = e;
            if self.price[e] < f64::INFINITY && self.certify() {
                self.accurate = true;
                self.pivot()?;
                pivoted = true;
            }
        }
        Ok(pivoted)
    }

    /// Find the leaving arc on the cycle formed by the entering arc. With
    /// uncapacitated arcs the entering arc can never be the bottleneck.
    /// Flow is pushed `source → target` along the entering arc, then from
    /// `target` up to `join` and from `join` down to `source`. Of the arcs
    /// that block (lose all their flow), the last met when the cycle is
    /// traversed in that direction from `join` leaves (Cunningham's rule):
    /// the first such arc from `source` upwards (`<`), unless one on the
    /// target's path ties or is smaller (`<=`, scanning from `target`
    /// upwards, so the one nearest `join` wins). Every cycle has an arc that
    /// loses flow: the source's own tree arc (it points up, and the flow
    /// comes down to the source), or, when the source is `join`, the target's
    /// arc to its parent row (it points down, and the flow leaves upwards).
    fn find_leaving_arc(&mut self) {
        let first = self.arc_source(self.in_arc);
        let second = self.arc_target(self.in_arc);
        let join = self.join;
        let mut delta = f64::INFINITY;
        let mut result = 0;
        let mut u_out = NONE;
        // Path join ⇝ first (flow travels downward): DIR_UP arcs lose flow.
        let mut u = first;
        while u != join {
            if self.pred_dir[u] == DIR_UP {
                let d = self.flow[self.pred[u]];
                if d < delta {
                    delta = d;
                    u_out = u;
                    result = 1;
                }
            }
            u = self.parent[u];
        }
        // Path second ⇝ join (flow travels upward): DIR_DOWN arcs lose flow.
        let mut u = second;
        while u != join {
            if self.pred_dir[u] == DIR_DOWN {
                let d = self.flow[self.pred[u]];
                if d <= delta {
                    delta = d;
                    u_out = u;
                    result = 2;
                }
            }
            u = self.parent[u];
        }
        self.delta = delta;
        self.u_out = u_out;
        if result == 1 {
            self.u_in = first;
            self.v_in = second;
        } else {
            self.u_in = second;
            self.v_in = first;
        }
    }

    /// Push `delta` around the cycle (nothing for a degenerate pivot).
    fn change_flow(&mut self) {
        let val = self.delta;
        if val > 0.0 {
            self.flow[self.in_arc] += val;
            let join = self.join;
            let mut u = self.arc_source(self.in_arc);
            while u != join {
                let e = self.pred[u];
                self.flow[e] -= (self.pred_dir[u] as f64) * val;
                u = self.parent[u];
            }
            let mut u = self.arc_target(self.in_arc);
            while u != join {
                let e = self.pred[u];
                self.flow[e] += (self.pred_dir[u] as f64) * val;
                u = self.parent[u];
            }
        }
    }

    /// The entering arc joins the tree, the leaving arc drops to its lower
    /// bound (its flow is exactly 0: flows are integers).
    fn exchange_arcs(&mut self) {
        self.state[self.in_arc] = STATE_TREE;
        self.price[self.in_arc] = f64::INFINITY;
        let e_out = self.pred[self.u_out];
        #[cfg(test)]
        assert_eq!(self.flow[e_out], 0.0, "leaving arc {e_out} keeps flow");
        self.state[e_out] = STATE_LOWER;
        if e_out < self.arc_num {
            self.price[e_out] = self.cost[e_out];
        }
    }

    /// Re-root the subtree of `u_in` under `v_in` and splice the thread list.
    fn update_tree_structure(&mut self) {
        let u_in = self.u_in;
        let v_in = self.v_in;
        let u_out = self.u_out;
        let join = self.join;
        let in_arc = self.in_arc;
        let old_rev_thread = self.rev_thread[u_out];
        let old_succ_num = self.succ_num[u_out];
        let old_last_succ = self.last_succ[u_out];
        let v_out = self.parent[u_out];

        if u_in == u_out {
            self.parent[u_in] = v_in;
            self.pred[u_in] = in_arc;
            self.pred_dir[u_in] = if u_in == self.arc_source(in_arc) {
                DIR_UP
            } else {
                DIR_DOWN
            };
            if self.thread[v_in] != u_out {
                let mut after = self.thread[old_last_succ];
                self.thread[old_rev_thread] = after;
                self.rev_thread[after] = old_rev_thread;
                after = self.thread[v_in];
                self.thread[v_in] = u_out;
                self.rev_thread[u_out] = v_in;
                self.thread[old_last_succ] = after;
                self.rev_thread[after] = old_last_succ;
            }
        } else {
            let thread_continue = if old_rev_thread == v_in {
                self.thread[old_last_succ]
            } else {
                self.thread[v_in]
            };

            let mut stem = u_in;
            let mut par_stem = v_in;
            let mut last = self.last_succ[u_in];
            let mut after = self.thread[last];
            self.thread[v_in] = u_in;
            self.dirty_revs.clear();
            self.dirty_revs.push(v_in);
            while stem != u_out {
                let next_stem = self.parent[stem];
                self.thread[last] = next_stem;
                self.dirty_revs.push(last);

                let before = self.rev_thread[stem];
                self.thread[before] = after;
                self.rev_thread[after] = before;

                self.parent[stem] = par_stem;
                par_stem = stem;
                stem = next_stem;

                last = if self.last_succ[stem] == self.last_succ[par_stem] {
                    self.rev_thread[par_stem]
                } else {
                    self.last_succ[stem]
                };
                after = self.thread[last];
            }
            self.parent[u_out] = par_stem;
            self.thread[last] = thread_continue;
            self.rev_thread[thread_continue] = last;
            self.last_succ[u_out] = last;

            if old_rev_thread != v_in {
                self.thread[old_rev_thread] = after;
                self.rev_thread[after] = old_rev_thread;
            }

            for k in 0..self.dirty_revs.len() {
                let u = self.dirty_revs[k];
                let t = self.thread[u];
                self.rev_thread[t] = u;
            }

            // Fix pred / pred_dir / succ_num / last_succ along the stem u_out → u_in.
            let mut tmp_sc = 0usize;
            let tmp_ls = self.last_succ[u_out];
            let mut u = u_out;
            let mut p = self.parent[u];
            while u != u_in {
                self.pred[u] = self.pred[p];
                self.pred_dir[u] = -self.pred_dir[p];
                tmp_sc += self.succ_num[u] - self.succ_num[p];
                self.succ_num[u] = tmp_sc;
                self.last_succ[p] = tmp_ls;
                u = p;
                p = self.parent[u];
            }
            self.pred[u_in] = in_arc;
            self.pred_dir[u_in] = if u_in == self.arc_source(in_arc) {
                DIR_UP
            } else {
                DIR_DOWN
            };
            self.succ_num[u_in] = old_succ_num;
        }

        // Ancestors of v_in whose subtree ended at v_in now end at the moved
        // subtree's last node. If that includes `join`, the second sweep below
        // must not revisit it (last_succ_out may equal old_last_succ).
        let up_limit_in = if self.last_succ[join] == v_in {
            join
        } else {
            NONE
        };
        let last_succ_out = self.last_succ[u_out];
        let mut u = v_in;
        while u != NONE && self.last_succ[u] == v_in {
            self.last_succ[u] = last_succ_out;
            u = self.parent[u];
        }
        // Ancestors of v_out whose subtree ended with the moved subtree.
        if join != old_rev_thread && v_in != old_rev_thread {
            let mut u = v_out;
            while u != up_limit_in && self.last_succ[u] == old_last_succ {
                self.last_succ[u] = old_rev_thread;
                u = self.parent[u];
            }
        } else if last_succ_out != old_last_succ {
            let mut u = v_out;
            while u != up_limit_in && self.last_succ[u] == old_last_succ {
                self.last_succ[u] = last_succ_out;
                u = self.parent[u];
            }
        }
        // succ_num on the two paths to join
        let mut u = v_in;
        while u != join {
            self.succ_num[u] += old_succ_num;
            u = self.parent[u];
        }
        let mut u = v_out;
        while u != join {
            self.succ_num[u] -= old_succ_num;
            u = self.parent[u];
        }
    }

    /// Shift potentials on the re-rooted subtree so the entering arc has zero
    /// reduced cost: for arc `s → t`, `C + π_s − π_t = 0`. Incremental, so
    /// it drifts; the potentials only guide the search, and
    /// [`Self::refresh_potentials`] recomputes them for the full pass.
    fn update_potential(&mut self) {
        let u_in = self.u_in;
        let v_in = self.v_in;
        let c = (self.pred_dir[u_in] as f64) * self.arc_cost(self.in_arc);
        let end = self.thread[self.last_succ[u_in]];
        let mut u = u_in;
        if self.accurate {
            // σ = π_v − π_u − c and π += σ in double-double
            let (s, t) = two_sum(self.pi[v_in], -self.pi[u_in]);
            let (s, t2) = two_sum(s, -c);
            let (sh, sl) = two_sum(s, t + t2 + (self.pi_lo[v_in] - self.pi_lo[u_in]));
            while u != end {
                let (h, l) = two_sum(self.pi[u], sh);
                (self.pi[u], self.pi_lo[u]) = two_sum(h, l + self.pi_lo[u] + sl);
                u = self.thread[u];
            }
        } else {
            let sigma = self.pi[v_in] - self.pi[u_in] - c;
            while u != end {
                self.pi[u] += sigma;
                u = self.thread[u];
            }
        }
    }

    /// One pivot on `self.in_arc`, whose cycle [`Self::certify`] has summed
    /// (and so found `join`).
    fn pivot(&mut self) -> Result<(), OtError> {
        if self.pivots >= self.max_pivots {
            return Err(OtError::IterationLimit);
        }
        self.pivots += 1;
        self.find_leaving_arc();
        self.change_flow();
        self.exchange_arcs();
        self.update_tree_structure();
        self.update_potential();
        #[cfg(test)]
        self.check_invariants();
        Ok(())
    }

    /// Debug-only structural check of the spanning-tree bookkeeping, of strong
    /// feasibility and of the integer flows.
    #[cfg(test)]
    fn check_invariants(&self) {
        let nn = self.node_num + 1;
        // thread is a preorder traversal starting at root; rev_thread inverse.
        let mut seen = vec![false; nn];
        let mut u = self.root;
        let mut order = Vec::with_capacity(nn);
        for _ in 0..nn {
            assert!(!seen[u], "thread cycle");
            seen[u] = true;
            order.push(u);
            let t = self.thread[u];
            assert_eq!(self.rev_thread[t], u, "rev_thread mismatch at {u}");
            u = t;
        }
        assert_eq!(u, self.root, "thread does not return to root");
        // succ_num / last_succ consistency: subtree of u occupies a contiguous
        // block of `succ_num[u]` entries in preorder starting at u.
        let mut pos = vec![0; nn];
        for (k, &v) in order.iter().enumerate() {
            pos[v] = k;
        }
        // the incremental updates drift by roundings of the largest potentials
        let big = self.pi.iter().fold(0.0_f64, |b, &x| b.max(x.abs()));
        for &v in &order {
            let end = pos[v] + self.succ_num[v] - 1;
            assert!(end < nn, "succ_num overflow at {v}");
            assert_eq!(order[end], self.last_succ[v], "last_succ mismatch at {v}");
            if v != self.root {
                let p = self.parent[v];
                assert!(
                    pos[p] < pos[v] && pos[v] < pos[p] + self.succ_num[p],
                    "parent block at {v}"
                );
                let e = self.pred[v];
                let (s, t) = (self.arc_source(e), self.arc_target(e));
                let dir = self.pred_dir[v];
                assert!(dir == DIR_UP || dir == DIR_DOWN, "bad pred_dir at {v}");
                let ok = if dir == DIR_UP {
                    s == v && t == p
                } else {
                    s == p && t == v
                };
                assert!(ok, "pred_dir {dir} wrong at {v}");
                assert_eq!(self.state[e], STATE_TREE);
                let f = self.flow[e];
                assert!(f >= 0.0 && f == f.round(), "flow {f} at {v}");
                assert!(f > 0.0 || dir == DIR_UP, "zero-flow arc points down at {v}");
                if e < self.arc_num {
                    assert_eq!(self.price[e], f64::INFINITY, "tree arc {e} priced");
                } else {
                    assert!(p == self.root && f == 0.0, "artificial arc at {v}");
                }
                let c = self.arc_cost(e);
                let rc = c + self.pi[s] - self.pi[t];
                assert!(
                    rc.abs() <= 1e-9 * (c.abs() + big),
                    "tree arc reduced cost {rc} at {v}"
                );
            }
        }
    }

    /// The plan (flows in units of [`Unit`]), its cost and fresh potentials
    /// as duals; massless columns, then massless rows, get the largest
    /// potentials their dual constraints allow.
    fn extract(&mut self) -> EmdSparse {
        self.refresh_potentials();
        let (n, m, cost) = (self.n, self.m, self.cost);
        // arcs off the tree are at their lower bound 0: the flow is on tree arcs
        let mut support: Vec<usize> = self.pred[..self.node_num]
            .iter()
            .copied()
            .filter(|&e| e < self.arc_num && self.flow[e] > 0.0)
            .collect();
        support.sort_unstable();
        let mass: Vec<f64> = support
            .iter()
            .map(|&e| self.unit.mass(self.flow[e]))
            .collect();
        let total = support
            .iter()
            .zip(&mass)
            .fold(0.0, |t, (&e, &p)| t + p * cost[e]);
        // Duals: reduced cost C_ij + π_i − π_j ≥ 0 ⇒ u_i = −π_i, v_j = π_j.
        let mut u: Vec<f64> = (0..n).map(|i| -self.pi[i]).collect();
        let mut v: Vec<f64> = (0..m).map(|j| self.pi[n + j]).collect();
        for j in (0..m).filter(|&j| !self.active[n + j]) {
            v[j] = (0..n)
                .filter(|&i| self.active[i])
                .map(|i| cost[i * m + j] - u[i])
                .fold(f64::INFINITY, f64::min);
        }
        for i in (0..n).filter(|&i| !self.active[i]) {
            u[i] = (0..m)
                .map(|j| cost[i * m + j] - v[j])
                .fold(f64::INFINITY, f64::min);
        }
        EmdSparse {
            support,
            mass,
            cost: total,
            u,
            v,
            pivots: self.pivots,
        }
    }
}

/// `min_k price_k + pi_i − pit_k` over a row segment, four lanes, branch-free
/// (`price` is `+∞` on tree arcs, so they never win).
#[inline]
fn segment_min(price: &[f64], pi_i: f64, pit: &[f64]) -> f64 {
    let pit = &pit[..price.len()];
    let mut mn = [f64::INFINITY; 4];
    let mut cc = price.chunks_exact(4);
    let mut pc = pit.chunks_exact(4);
    for (c, p) in (&mut cc).zip(&mut pc) {
        for l in 0..4 {
            let v = c[l] + pi_i - p[l];
            mn[l] = if v < mn[l] { v } else { mn[l] };
        }
    }
    let lo = if mn[1] < mn[0] { mn[1] } else { mn[0] };
    let hi = if mn[3] < mn[2] { mn[3] } else { mn[2] };
    let mut out = if hi < lo { hi } else { lo };
    for (&c, &p) in cc.remainder().iter().zip(pc.remainder()) {
        let v = c + pi_i - p;
        if v < out {
            out = v;
        }
    }
    out
}

/// What one unit of integer flow is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Unit {
    /// A mass every mass is a whole multiple of (the smallest positive one).
    Mass(f64),
    /// `2^-K`: the masses were scaled by `2^K` and rounded.
    Pow2(i32),
}

impl Unit {
    fn mass(self, flow: f64) -> f64 {
        match self {
            Unit::Mass(w) => flow * w,
            Unit::Pow2(k) => scale2(flow, -k),
        }
    }
}

/// The masses as integers. If every mass is `k·w` (in floating point) for a
/// whole `k`, `w` the smallest positive mass, with equal totals below `2⁵²`,
/// the integers are the `k` (uniform masses: all 1). Otherwise `a` and `b`
/// times `2^K`, with `K` putting `Σa · 2^K` in `[2⁵¹, 2⁵²)`, rounded; the
/// side with the larger total gives up the difference from its largest
/// mass, so the totals agree exactly. Returns the unit and the integers.
fn integer_masses(a: &[f64], b: &[f64]) -> (Unit, Vec<f64>, Vec<f64>) {
    let w = a
        .iter()
        .chain(b)
        .fold(f64::INFINITY, |s, &x| if x > 0.0 && x < s { x } else { s });
    let whole = |q: &[f64]| -> Option<Vec<f64>> {
        let k: Vec<f64> = q.iter().map(|&x| (x / w).round()).collect();
        k.iter().zip(q).all(|(&k, &x)| k * w == x).then_some(k)
    };
    if let (Some(ka), Some(kb)) = (whole(a), whole(b)) {
        let s: f64 = ka.iter().sum();
        if s == kb.iter().sum::<f64>() && s <= 2f64.powi(52) {
            return (Unit::Mass(w), ka, kb);
        }
    }
    let k = 51 - exponent(a.iter().sum());
    let mut qa: Vec<f64> = a.iter().map(|&x| scale2(x, k).round()).collect();
    let mut qb: Vec<f64> = b.iter().map(|&x| scale2(x, k).round()).collect();
    let (sa, sb): (f64, f64) = (qa.iter().sum(), qb.iter().sum());
    let largest = |q: &[f64]| (0..q.len()).fold(0, |t, i| if q[i] > q[t] { i } else { t });
    if sa > sb {
        let t = largest(&qa);
        qa[t] -= sa - sb;
    } else if sb > sa {
        let t = largest(&qb);
        qb[t] -= sb - sa;
    }
    (Unit::Pow2(k), qa, qb)
}

/// [`segment_min`] with double-double potentials: `min_k price_k + (pi_i −
/// pit_k) + (lo_i − plo_k)`. The high parts of potentials that are close
/// cancel exactly, so the value keeps the low parts' precision.
#[inline]
fn segment_min_dd(price: &[f64], pi_i: f64, lo_i: f64, pit: &[f64], plo: &[f64]) -> f64 {
    let (pit, plo) = (&pit[..price.len()], &plo[..price.len()]);
    let mut mn = [f64::INFINITY; 4];
    let mut cc = price.chunks_exact(4);
    let mut pc = pit.chunks_exact(4);
    let mut lc = plo.chunks_exact(4);
    for ((c, p), l) in (&mut cc).zip(&mut pc).zip(&mut lc) {
        for k in 0..4 {
            let v = c[k] + (pi_i - p[k]) + (lo_i - l[k]);
            mn[k] = if v < mn[k] { v } else { mn[k] };
        }
    }
    let lo = if mn[1] < mn[0] { mn[1] } else { mn[0] };
    let hi = if mn[3] < mn[2] { mn[3] } else { mn[2] };
    let mut out = if hi < lo { hi } else { lo };
    for ((&c, &p), &l) in cc
        .remainder()
        .iter()
        .zip(pc.remainder())
        .zip(lc.remainder())
    {
        let v = c + (pi_i - p) + (lo_i - l);
        if v < out {
            out = v;
        }
    }
    out
}

/// The first `j` attaining `min_j price_j + closed_j` (`closed_j` is 0 or
/// `+∞`), lane-wise like [`segment_min`].
fn cheapest(price: &[f64], closed: &[f64]) -> usize {
    let mut mn = [f64::INFINITY; 4];
    let mut pc = price.chunks_exact(4);
    let mut cc = closed.chunks_exact(4);
    for (p, c) in (&mut pc).zip(&mut cc) {
        for l in 0..4 {
            let v = p[l] + c[l];
            mn[l] = if v < mn[l] { v } else { mn[l] };
        }
    }
    let mut best = mn[0].min(mn[1]).min(mn[2].min(mn[3]));
    for (&p, &c) in pc.remainder().iter().zip(cc.remainder()) {
        best = best.min(p + c);
    }
    assert!(best < f64::INFINITY, "a row with mass and no open column");
    price
        .iter()
        .zip(closed)
        .position(|(&p, &c)| p + c == best)
        .unwrap()
}

/// `x + y` as `(s, e)` with `s + e = x + y` exactly (Knuth's TwoSum).
#[inline]
fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let s = x + y;
    let t = s - x;
    (s, (x - (s - t)) + (y - t))
}

/// `max_k |x_k|`, four lanes (vectorises; no `f64::max`, whose NaN rules
/// differ from wasm's `f64.max`).
fn abs_max(x: &[f64]) -> f64 {
    let mut mx = [0.0f64; 4];
    let mut ch = x.chunks_exact(4);
    for q in &mut ch {
        for l in 0..4 {
            let a = q[l].abs();
            mx[l] = if a > mx[l] { a } else { mx[l] };
        }
    }
    let mut m = if mx[1] > mx[0] { mx[1] } else { mx[0] };
    let h = if mx[3] > mx[2] { mx[3] } else { mx[2] };
    m = if h > m { h } else { m };
    for &q in ch.remainder() {
        if q.abs() > m {
            m = q.abs();
        }
    }
    m
}

/// The largest float below `x`.
fn down(x: f64) -> f64 {
    if x > 0.0 {
        f64::from_bits(x.to_bits() - 1)
    } else if x < 0.0 {
        f64::from_bits(x.to_bits() + 1)
    } else {
        -f64::from_bits(1)
    }
}

/// `t₀ + t₁ + t₂ + t₃` with error-free sums (twice the working precision),
/// and `Σ |t_k|`.
fn sum4(t: [f64; 4]) -> (f64, f64) {
    let (mut s, mut e, mut abs) = (t[0], 0.0, t[0].abs());
    for &x in &t[1..] {
        let (h, l) = two_sum(s, x);
        s = h;
        e += l;
        abs += x.abs();
    }
    (s + e, abs)
}

/// `⌊log₂ x⌋` for a positive finite `x` (subnormals included).
fn exponent(x: f64) -> i32 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e == 0 {
        63 - bits.leading_zeros() as i32 - 1074
    } else {
        e - 1023
    }
}

/// `x · 2^k`, exact while the result is normal, for any `k` the masses need.
fn scale2(mut x: f64, mut k: i32) -> f64 {
    while k > 1000 {
        x *= 2f64.powi(1000);
        k -= 1000;
    }
    while k < -1000 {
        x *= 2f64.powi(-1000);
        k += 1000;
    }
    x * 2f64.powi(k)
}

/// Certify an [`EmdResult`] by LP duality, with tolerances scaled by the
/// costs that plans actually move, never by the largest entry of `cost`.
/// Returns a description of the first violated condition. This is an
/// independent check of optimality that does not trust the solver.
///
/// **Rule.** Write `b'_j = b_j · Σa / Σb` (the targets the solver balanced
/// to), `r_i = Σ_j P_ij` and `c_j = Σ_i P_ij` (the plan's marginals),
/// `R_ij = C_ij − u_i − v_j` (reduced costs), `S = Σ_ij P_ij |C_ij|`,
/// `G = Σ_ij P_ij |R_ij|` (complementary slackness) and
/// `V = Σ_ij min(r_i, c_j) · max(0, −R_ij − tol · |C_ij|)` (dual
/// infeasibility beyond `tol` times each arc's own cost, weighted by the most
/// mass a plan with these marginals can put on the arc). The result is
/// accepted if and only if
///
/// 1. the shapes match and every `C_ij`, `u_i`, `v_j` is finite;
/// 2. `|r_i − a_i| < tol` for every `i` and `|c_j − b'_j| < tol` for every
///    `j` (masses, absolute);
/// 3. `P_ij ≥ 0` for every `(i, j)`;
/// 4. `|⟨P, C⟩ − cost| ≤ tol · S`;
/// 5. `G + V ≤ tol · S`.
///
/// Every comparison fails on `NaN`. Then every plan `Q ≥ 0` with the
/// marginals of `P` has `⟨P, C⟩ ≤ ⟨Q, C⟩ + tol · (S + ⟨Q, |C|⟩)`: the
/// potentials cancel (`Σ_ij (P_ij − Q_ij)(u_i + v_j) = 0`), so
/// `⟨P, C⟩ − ⟨Q, C⟩ = ⟨P, R⟩ − ⟨Q, R⟩ ≤ G + V + tol · ⟨Q, |C|⟩`, using
/// `Q_ij ≤ min(r_i, c_j)`. `R_ij` is evaluated with error-free sums
/// (TwoSum), within `2⁻⁵³ |R_ij| + 2⁻¹⁰⁴ (|C_ij| + |u_i| + |v_j|)`
/// of its exact value, so large potentials cannot round a violation away;
/// `S`, `G`, `V` and `⟨P, C⟩` are plain sums in row-major order. Potentials
/// computed in floating point carry rounding of order `2⁻⁵³ |u_i|`,
/// `2⁻⁵³ |v_j|`, which enters `G` and `V`: when the potentials are so much
/// larger than the costs that this exceeds `tol · S`, the result is rejected
/// even if the plan is optimal.
///
/// Until 2026-10-05 conditions 4 and 5 were `|⟨P, C⟩ − cost| < tol · max(1,
/// max |C|)`, `u_i + v_j ≤ C_ij + tol · max(1, max |C|)` and
/// `|Σ a_i u_i + Σ b'_j v_j − ⟨P, C⟩| < tol · max(1, max |C|)`: one far pair
/// (`|C| = 10¹⁸`, a cost no plan uses) let plans up to 1.9 % above the
/// optimum, with `u = v = 0`, be certified.
pub fn verify(a: &[f64], b: &[f64], cost: &[f64], r: &EmdResult, tol: f64) -> Result<(), String> {
    let n = a.len();
    let m = b.len();
    if r.plan.len() != n * m || r.u.len() != n || r.v.len() != m || cost.len() != n * m {
        return Err("shape mismatch".into());
    }
    if !cost.iter().chain(&r.u).chain(&r.v).all(|x| x.is_finite()) {
        return Err("non-finite cost or potential".into());
    }
    let scale = a.iter().sum::<f64>() / b.iter().sum::<f64>();
    let mut rows = vec![0.0; n];
    let mut cols = vec![0.0; m];
    for i in 0..n {
        for j in 0..m {
            rows[i] += r.plan[i * m + j];
            cols[j] += r.plan[i * m + j];
        }
    }
    for i in 0..n {
        if !((rows[i] - a[i]).abs() < tol) {
            return Err(format!("row marginal {i}: {} vs {}", rows[i], a[i]));
        }
    }
    for j in 0..m {
        let target = b[j] * scale;
        if !((cols[j] - target).abs() < tol) {
            return Err(format!("column marginal {j}: {} vs {target}", cols[j]));
        }
    }
    let (mut primal, mut s, mut g, mut viol) = (0.0, 0.0, 0.0, 0.0);
    let (mut worst, mut at, mut at_rc) = (0.0, (0, 0), 0.0);
    for i in 0..n {
        for j in 0..m {
            let (p, c) = (r.plan[i * m + j], cost[i * m + j]);
            if !(p >= 0.0) {
                return Err(format!("negative plan entry at ({i},{j})"));
            }
            let rc = reduced_cost(c, r.u[i], r.v[j]);
            primal += p * c;
            s += p * c.abs();
            g += p * rc.abs();
            let w = rows[i].min(cols[j]) * (-rc - tol * c.abs());
            if w > 0.0 {
                viol += w;
                if w > worst {
                    (worst, at, at_rc) = (w, (i, j), rc);
                }
            }
        }
    }
    if !((primal - r.cost).abs() <= tol * s) {
        return Err(format!(
            "reported cost {} differs from ⟨P, C⟩ = {primal}",
            r.cost
        ));
    }
    if !(g + viol <= tol * s) {
        let (i, j) = at;
        let sums = format!(
            "slackness {g:e} + violations {viol:e} > tol · S = {:e}",
            tol * s
        );
        return Err(if viol > g {
            format!("dual infeasible at ({i},{j}): C − u − v = {at_rc:e}; {sums}")
        } else {
            format!("duality gap: {sums}")
        });
    }
    Ok(())
}

/// `c − u − v` as `s₂ + (e₁ + e₂)` from two error-free sums (Knuth's TwoSum:
/// `s + e` is exactly `x + y`): within `2⁻⁵³ |R| + 2⁻¹⁰⁴ (|c| + |u| + |v|)` of
/// the exact value `R`, where the rounding of the plain expression grows with
/// `|u| + |v|`.
#[inline]
fn reduced_cost(c: f64, u: f64, v: f64) -> f64 {
    let (s1, e1) = two_sum(c, -u);
    let (s2, e2) = two_sum(s1, -v);
    s2 + (e1 + e2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LP duality certificate (fails the test with the verifier's message).
    pub(crate) fn certify(a: &[f64], b: &[f64], c: &[f64], r: &EmdResult, tol: f64) {
        assert_eq!(verify(a, b, c, r, tol), Ok(()));
    }

    #[test]
    fn identity_cost_is_zero() {
        let a = [0.2, 0.3, 0.5];
        let c = [0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let r = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
        assert!(r.cost.abs() < 1e-15);
        certify(&a, &a, &c, &r, 1e-12);
    }

    #[test]
    fn hand_solved_2x2() {
        // a=(0.4,0.6), b=(0.5,0.5), C=[[1,3],[2,1]]: send 0.4 from 0→0 (1),
        // 0.1 from 1→0 (2), 0.5 from 1→1 (1) ⇒ 0.4+0.2+0.5 = 1.1.
        let a = [0.4, 0.6];
        let b = [0.5, 0.5];
        let c = [1.0, 3.0, 2.0, 1.0];
        let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        assert!((r.cost - 1.1).abs() < 1e-12, "cost={}", r.cost);
        assert!(
            (r.plan[0] - 0.4).abs() < 1e-12
                && (r.plan[2] - 0.1).abs() < 1e-12
                && (r.plan[3] - 0.5).abs() < 1e-12
        );
        certify(&a, &b, &c, &r, 1e-12);
    }

    #[test]
    fn random_instances_are_certified_optimal() {
        // Deterministic LCG so the test needs no RNG crate.
        let mut s: u64 = 0x9E3779B97F4A7C15;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for &(n, m) in &[
            (1, 1),
            (1, 5),
            (5, 1),
            (3, 4),
            (7, 7),
            (10, 13),
            (30, 25),
            (64, 64),
        ] {
            for _ in 0..3 {
                let a: Vec<f64> = (0..n).map(|_| next() + 0.05).collect();
                let sa: f64 = a.iter().sum();
                let a: Vec<f64> = a.iter().map(|x| x / sa).collect();
                let b: Vec<f64> = (0..m).map(|_| next() + 0.05).collect();
                let sb: f64 = b.iter().sum();
                let b: Vec<f64> = b.iter().map(|x| x / sb).collect();
                let c: Vec<f64> = (0..n * m).map(|_| next() * 10.0).collect();
                let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
                certify(&a, &b, &c, &r, 1e-10);
                let nnz = r.plan.iter().filter(|&&p| p > 0.0).count();
                let bound = n + m - 1;
                assert!(
                    nnz <= bound,
                    "basic solution has ≤ n+m−1 nonzeros ({nnz} > {bound})"
                );
            }
        }
    }

    #[test]
    fn degenerate_integer_costs_terminate() {
        // Many ties ⇒ degenerate pivots; must still terminate and certify.
        let n = 20;
        let a = vec![1.0 / n as f64; n];
        let mut c = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                c[i * n + j] = ((i * 7 + j * 3) % 5) as f64;
            }
        }
        let r = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
        certify(&a, &a, &c, &r, 1e-12);
    }

    #[test]
    fn custom_pivot_limit_is_honoured() {
        let mut s: u64 = 0x2545F4914F6CDD1D;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        // unequal masses: the simplex (equal masses on a square problem take the assignment path)
        let a: Vec<f64> = (1..=10).map(|k| k as f64 / 55.0).collect();
        let c: Vec<f64> = (0..100).map(|_| next()).collect();
        // Enough pivots: succeeds and reports the count.
        let r = emd(&a, &a, &c, &EmdOptions { max_pivots: 1000 }).unwrap();
        certify(&a, &a, &c, &r, 1e-12);
        assert!(r.pivots > 1 && r.pivots <= 1000);
        // Too few: IterationLimit.
        let e = emd(&a, &a, &c, &EmdOptions { max_pivots: 1 }).unwrap_err();
        assert_eq!(e, OtError::IterationLimit);
    }

    /// Smallest `⟨P, C⟩ · n` over the permutations of `0..n` (brute force).
    fn brute_assignment(n: usize, c: &[f64]) -> f64 {
        fn rec(i: usize, n: usize, c: &[f64], used: &mut [bool], acc: f64, best: &mut f64) {
            if i == n {
                *best = best.min(acc);
                return;
            }
            for j in 0..n {
                if !used[j] {
                    used[j] = true;
                    rec(i + 1, n, c, used, acc + c[i * n + j], best);
                    used[j] = false;
                }
            }
        }
        let mut best = f64::INFINITY;
        rec(0, n, c, &mut vec![false; n], 0.0, &mut best);
        best
    }

    #[test]
    fn small_assignments_are_optimal() {
        // Equal masses on a square problem up to ASSIGNMENT_MAX take the
        // shortest-augmenting-path route: brute force over all permutations,
        // on continuous, integer (ties) and negative costs.
        let mut s: u64 = 0x2545F4914F6CDD1D;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for n in 1..=7 {
            for kind in 0..3 {
                let c: Vec<f64> = (0..n * n)
                    .map(|_| match kind {
                        0 => next(),
                        1 => (next() * 4.0).floor(),
                        _ => next() - 0.5,
                    })
                    .collect();
                let a = vec![1.0 / n as f64; n];
                let r = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
                let want = brute_assignment(n, &c) / n as f64;
                assert!(
                    (r.cost - want).abs() <= 1e-14 * want.abs().max(1.0),
                    "n={n} kind={kind}"
                );
                assert_eq!(r.pivots, 0);
                certify(&a, &a, &c, &r, 1e-12);
            }
        }
    }

    #[test]
    fn small_assignment_falls_back_when_its_prices_lose_precision() {
        // Clusters 10⁶ apart at q = 3 with more x than y points near: mass must
        // cross, the prices reach 10¹⁸ and can no longer separate the costs
        // inside a cluster; the test on the pairs basis then fails and the
        // simplex solves the problem, exactly.
        let mut s: u64 = 0x1234_5678_9ABC_DEF1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = 8;
        let mut fallbacks = 0;
        for trial in 0..20 {
            let near = 2 + trial % 5;
            let mut px: Vec<[f64; 2]> = (0..n).map(|_| [next(), next()]).collect();
            let mut py: Vec<[f64; 2]> = (0..n).map(|_| [next(), next()]).collect();
            for p in &mut px[near..] {
                p[0] += 1e6;
            }
            for p in &mut py[n - near..] {
                p[0] += 1e6;
            }
            let c: Vec<f64> = (0..n * n)
                .map(|e| {
                    let (u, v) = (px[e / n], py[e % n]);
                    let (dx, dy) = (u[0] - v[0], u[1] - v[1]);
                    let d = (dx * dx + dy * dy).sqrt();
                    d * d * d
                })
                .collect();
            let a = vec![1.0 / n as f64; n];
            fallbacks += usize::from(assignment(n, &c, a[0]).is_none());
            let r = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
            let want = brute_assignment(n, &c) / n as f64;
            assert!((r.cost - want).abs() <= 1e-15 * want, "trial {trial}");
        }
        assert!(fallbacks > 10, "{fallbacks}");
    }

    #[test]
    fn small_assignments_stay_exact_when_prices_dwarf_the_costs() {
        // Clusters 10⁴ apart at q = 3, more x than y points in one cluster:
        // costs up to 10¹² separate pairs 10⁻³ apart, and the search's prices
        // round to units of 10⁻⁴. Arcs fail their sums, potentials rise past
        // the screen's margins and whole columns are screened again (some
        // then find new doubtful arcs); every result is the optimum.
        let mut s: u64 = 0x1234_5678_9ABC_DEF1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        for n in 6..=8 {
            for trial in 0..120 {
                let near = 1 + trial % (n - 1);
                let mut px: Vec<[f64; 2]> = (0..n).map(|_| [next(), next()]).collect();
                let mut py: Vec<[f64; 2]> = (0..n).map(|_| [next(), next()]).collect();
                for p in &mut px[near..] {
                    p[0] += 1e4;
                }
                for p in &mut py[n - near..] {
                    p[0] += 1e4;
                }
                let c: Vec<f64> = (0..n * n)
                    .map(|e| {
                        let (u, v) = (px[e / n], py[e % n]);
                        let (dx, dy) = (u[0] - v[0], u[1] - v[1]);
                        (dx * dx + dy * dy).sqrt().powf(3.0)
                    })
                    .collect();
                let a = vec![1.0 / n as f64; n];
                let want = brute_assignment(n, &c) / n as f64;
                let r = assignment(n, &c, a[0]).expect("certified");
                assert!((r.cost - want).abs() <= 1e-15 * want, "n={n} trial={trial}");
            }
        }
    }

    #[test]
    fn down_is_the_next_float_below() {
        assert_eq!(down(1.0), 1.0 - f64::EPSILON / 2.0);
        assert_eq!(down(-1.0), -1.0 - f64::EPSILON);
        assert_eq!(down(0.0), -f64::from_bits(1));
        assert_eq!(down(-0.0), -f64::from_bits(1));
    }

    #[test]
    fn integer_masses_balance_exactly() {
        // Σa = 1 + 2⁻⁵⁰ against Σb = 1: K = 51, and the two extra units come off
        // the largest mass of a; then the other way round.
        let (big, even) = ([0.5, 0.5 + 2f64.powi(-50)], [0.5, 0.5]);
        let (k, qa, qb) = integer_masses(&big, &even);
        let half = vec![2f64.powi(50); 2];
        assert_eq!(
            (k, qa.clone(), qb.clone()),
            (Unit::Pow2(51), half.clone(), half)
        );
        let (_, qb2, qa2) = integer_masses(&even, &big);
        assert_eq!((qa2, qb2), (qa, qb));
        // whole multiples of the smallest mass, equal totals: exact units
        let third = 1.0 / 3.0;
        assert_eq!(
            integer_masses(&[third; 3], &[2.0 * third, third]),
            (Unit::Mass(third), vec![1.0; 3], vec![2.0, 1.0])
        );
        // whole multiples, unequal totals: powers of two
        assert!(matches!(
            integer_masses(&[0.5, 0.5], &[0.25, 0.25]).0,
            Unit::Pow2(_)
        ));
        // 2^K reaches 2^1081 for subnormal totals and back
        assert_eq!(exponent(1.0), 0);
        assert_eq!(exponent(f64::MIN_POSITIVE / 4.0), -1024);
        assert_eq!(scale2(scale2(3e-310, 1081), -1081), 3e-310);
        assert_eq!(scale2(1.0, -1074), f64::from_bits(1));
    }

    #[test]
    fn tiny_and_subnormal_masses_are_transported() {
        // Masses are integers times 2^-K, within 2⁻⁵² Σa of the given ones.
        for w in [1e-300, 3e-310] {
            let a = [w, 2.0 * w];
            let c = [1.0, 0.0, 0.0, 1.0];
            let r = emd(&a, &[2.0 * w, w], &c, &EmdOptions::default()).unwrap();
            let want = [0.0, w, 2.0 * w, 0.0];
            for (p, q) in r.plan.iter().zip(want) {
                assert!(
                    (p - q).abs() <= 3.0 * w * 2f64.powi(-52),
                    "w = {w:e}: {:?}",
                    r.plan
                );
            }
            assert_eq!(r.cost, 0.0);
        }
    }

    #[test]
    fn the_full_pass_catches_what_the_search_gets_wrong() {
        // The potentials only guide the search. Hidden improvements: with
        // every column potential pushed down, nothing looks improving to the
        // search, and the full pass (fresh potentials) still pivots the greedy
        // start (row 0 → column 0, then row 1 → column 1: cost 1 + 100, two
        // trees) to the optimum (2 + 1): a degenerate pivot joins the trees,
        // a second exchanges the mass.
        let a = [0.5, 0.5];
        let c = [1.0, 2.0, 1.0, 100.0];
        let mut ns = NetworkSimplex::new(2, 2, &c, &EmdOptions::default());
        ns.init(&a, &a);
        ns.pi[2] = -1e9;
        ns.pi[3] = -1e9;
        ns.solve().unwrap();
        let r = EmdResult::from(ns.extract());
        assert_eq!((r.cost, r.pivots), (1.5, 2));
        certify(&a, &a, &c, &r, 1e-12);
        // Improvements that are not: arcs that only look improving fail their
        // cycle sums, are set aside, and the solve ends without a pivot.
        ns.pi[2] = 1e9;
        ns.pi[3] = 1e9;
        ns.solve().unwrap();
        assert_eq!((ns.extract().cost, ns.pivots), (1.5, 2));
    }

    #[test]
    fn verify_rejects_tampered_results() {
        let a = [0.4, 0.6];
        let b = [0.5, 0.5];
        let c = [1.0, 3.0, 2.0, 1.0];
        let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        assert!(verify(&a, &b, &c, &r, 1e-12).is_ok());
        let mut bad = r.clone();
        bad.plan[0] += 0.1;
        assert!(verify(&a, &b, &c, &bad, 1e-12)
            .unwrap_err()
            .contains("row marginal"));
        let mut bad = r.clone();
        bad.plan[0] += 0.1;
        bad.plan[1] -= 0.1;
        assert!(verify(&a, &b, &c, &bad, 1e-12)
            .unwrap_err()
            .contains("column marginal"));
        let mut bad = r.clone();
        bad.plan.swap(1, 2);
        // rows: [0.4, 0.1? ...] -> row 0 = 0.4+0.1? no: plan = [0.4,0,0.1,0.5] -> swap(1,2) = [0.4,0.1,0,0.5]
        // row sums 0.5 / 0.5 ≠ a  => row marginal error first
        assert!(verify(&a, &b, &c, &bad, 1e-12).is_err());
        let mut bad = r.clone();
        bad.u[0] += 10.0;
        assert!(verify(&a, &b, &c, &bad, 1e-12)
            .unwrap_err()
            .contains("dual infeasible"));
        let mut bad = r.clone();
        bad.cost += 1.0;
        assert!(verify(&a, &b, &c, &bad, 1e-12)
            .unwrap_err()
            .contains("differs from"));
        // consistent plan and cost but wrong potentials: a duality gap
        let mut bad = r.clone();
        bad.u = vec![-100.0; 2];
        assert!(verify(&a, &b, &c, &bad, 1e-12)
            .unwrap_err()
            .contains("duality gap"));
        let mut bad = r.clone();
        bad.plan[3] = -0.5;
        bad.plan[2] += 0.5; // keep... marginals broken anyway; negativity is checked after marginals
        assert!(verify(&a, &b, &c, &bad, 1e-12).is_err());
        let mut bad = r.clone();
        bad.u.pop();
        assert_eq!(
            verify(&a, &b, &c, &bad, 1e-12).unwrap_err(),
            "shape mismatch"
        );
        let mut bad = r.clone();
        bad.v[1] = f64::NAN;
        assert_eq!(
            verify(&a, &b, &c, &bad, 1e-12).unwrap_err(),
            "non-finite cost or potential"
        );
    }

    #[test]
    fn verify_tolerances_follow_the_costs_plans_move() {
        // Two near pairs and a far pair: a plan that swaps the near pairs costs
        // 4/3 instead of 2/3. With u = v = 0 the old rule's tolerances,
        // tol · max |C| = 10⁻⁹ · 10¹⁸, certified it; now G = S = 4/3 > tol · S.
        let a = [1.0 / 3.0; 3];
        let c = [1.0, 2.0, 1e18, 2.0, 1.0, 1e18, 1e18, 1e18, 0.0];
        let swapped = EmdResult {
            plan: vec![0.0, a[0], 0.0, a[0], 0.0, 0.0, 0.0, 0.0, a[0]],
            cost: 4.0 / 3.0,
            u: vec![0.0; 3],
            v: vec![0.0; 3],
            pivots: 0,
        };
        assert!(verify(&a, &a, &c, &swapped, 1e-9)
            .unwrap_err()
            .starts_with("duality gap"));
        let r = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
        assert!((r.cost - 2.0 / 3.0).abs() < 1e-15);
        certify(&a, &a, &c, &r, 1e-12);
    }

    #[test]
    fn verify_evaluates_reduced_costs_exactly() {
        // The swap costs 1, the identity 0. With u = 2⁶⁰, v = −2⁶⁰ the plain
        // expression (1 − 2⁶⁰) + 2⁶⁰ rounds to 0 on every arc, so the swap
        // would look complementary; the exact reduced cost is 1.
        let a = [0.5, 0.5];
        let c = [0.0, 1.0, 1.0, 0.0];
        let k = (1u64 << 60) as f64;
        assert_eq!((1.0 - k) + k, 0.0);
        let swapped = EmdResult {
            plan: vec![0.0, 0.5, 0.5, 0.0],
            cost: 1.0,
            u: vec![k; 2],
            v: vec![-k; 2],
            pivots: 0,
        };
        assert!(verify(&a, &a, &c, &swapped, 1e-9)
            .unwrap_err()
            .starts_with("duality gap"));
        let identity = EmdResult {
            plan: vec![0.5, 0.0, 0.0, 0.5],
            cost: 0.0,
            ..swapped
        };
        certify(&a, &a, &c, &identity, 1e-12);
    }

    #[test]
    fn verify_ignores_dual_constraints_no_plan_can_use() {
        // Row 2 has no mass, so no plan with these marginals puts flow on its
        // arcs; its potential may violate them. The same violation on a row
        // with mass is rejected.
        let a = [0.5, 0.5, 0.0];
        let b = [0.5, 0.5];
        let c = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let r = EmdResult {
            plan: vec![0.5, 0.0, 0.0, 0.5, 0.0, 0.0],
            cost: 0.0,
            u: vec![0.0, 0.0, 100.0],
            v: vec![0.0, 0.0],
            pivots: 0,
        };
        certify(&a, &b, &c, &r, 1e-12);
        let mut bad = r.clone();
        bad.u[0] = 100.0;
        assert!(verify(&a, &b, &c, &bad, 1e-12)
            .unwrap_err()
            .starts_with("dual infeasible at (0,0)"));
    }

    #[test]
    fn a_far_pair_does_not_hide_small_improvements() {
        // X ≈ Y (noise 1e-2) in the unit square plus one pair far from
        // everything, cost |x − y|³: the far pair can only match itself, so
        // the optimum is that pair plus the optimum of the rest. Its cross
        // costs (~10^18) once set the pricing tolerance (~10^6): the returned
        // cost was up to 2 % above the optimum (seeds 2 and 7 at n = 200).
        let n = 200;
        let cost = |x: &[[f64; 2]], y: &[[f64; 2]]| -> Vec<f64> {
            let m = y.len();
            (0..x.len() * m)
                .map(|e| {
                    let (u, v) = (x[e / m], y[e % m]);
                    ((u[0] - v[0]).powi(2) + (u[1] - v[1]).powi(2))
                        .sqrt()
                        .powi(3)
                })
                .collect()
        };
        for seed in 1..=8u64 {
            let mut s = seed;
            let mut next = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut x: Vec<[f64; 2]> = (0..n).map(|_| [next(), next()]).collect();
            let mut y: Vec<[f64; 2]> = x
                .iter()
                .map(|p| [p[0] + 1e-2 * (next() - 0.5), p[1] + 1e-2 * (next() - 0.5)])
                .collect();
            x[0] = [1e6, 1e6];
            y[0] = [1e6 + 1e-2, 1e6];
            let a = vec![1.0 / n as f64; n];
            let c = cost(&x, &y);
            let full = emd(&a, &a, &c, &EmdOptions::default()).unwrap();
            let rest = emd(
                &a[1..],
                &a[1..],
                &cost(&x[1..], &y[1..]),
                &EmdOptions::default(),
            )
            .unwrap();
            let want = rest.cost + c[0] / n as f64;
            assert!(
                (full.cost - want).abs() <= 1e-12 * want,
                "seed {seed}: {} vs {want}",
                full.cost
            );
        }
    }

    #[test]
    fn diagonal_matching_equals_the_certified_full_lp() {
        // Diagonal-augmented matching problems (persistence diagrams): the
        // diagonal start and the pruned arcs must reach the optimum of the
        // full LP, which `emd` + `verify` certify; the tree invariants are
        // checked after every pivot in this build. When some pair is matched
        // the diagonal–diagonal arc is basic and the duals certify the full
        // problem as well.
        let mut s: u64 = 0x5DEECE66D;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut certified_with_pairs = 0;
        for &(n, m) in &[(1, 1), (1, 4), (3, 1), (5, 5), (8, 6), (12, 12), (20, 15)] {
            for q in [1.0, 2.0] {
                let pt = |r: &mut dyn FnMut() -> f64| {
                    let b = r() * 3.0;
                    [b, b + r() * r() * 2.0]
                };
                let x: Vec<[f64; 2]> = (0..n).map(|_| pt(&mut next)).collect();
                let y: Vec<[f64; 2]> = (0..m).map(|_| pt(&mut next)).collect();
                let (rows, cols) = (n + 1, m + 1);
                let mut c = vec![0.0; rows * cols];
                let d = |u: [f64; 2], v: [f64; 2]| -> f64 {
                    let t = (u[0] - v[0]).abs().max((u[1] - v[1]).abs());
                    t.powf(q)
                };
                let h = |u: [f64; 2]| ((u[1] - u[0]) * 0.5).powf(q);
                for i in 0..n {
                    for j in 0..m {
                        c[i * cols + j] = d(x[i], y[j]);
                    }
                    c[i * cols + m] = h(x[i]);
                }
                for j in 0..m {
                    c[n * cols + j] = h(y[j]);
                }
                let mut a = vec![1.0; rows];
                a[n] = m as f64;
                let mut b = vec![1.0; cols];
                b[m] = n as f64;
                let full = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
                certify(&a, &b, &c, &full, 1e-9);
                let r = EmdResult::from(diagonal_matching(n, m, &c).unwrap());
                assert!((r.cost - full.cost).abs() <= 1e-12 * full.cost.max(1.0));
                assert!(r
                    .plan
                    .iter()
                    .all(|&p| p == 0.0 || p == 1.0 || p == r.plan[n * cols + m]));
                if r.plan[n * cols + m] > 0.5 {
                    certify(&a, &b, &c, &r, 1e-9);
                    certified_with_pairs += 1;
                }
            }
        }
        assert!(certified_with_pairs >= 6);
    }

    #[test]
    fn negative_entry_is_caught_when_marginals_hold() {
        // Construct a fake result with a negative entry but correct marginals.
        let a = [0.5, 0.5];
        let b = [0.5, 0.5];
        let c = [0.0, 1.0, 1.0, 0.0];
        let fake = EmdResult {
            plan: vec![0.6, -0.1, -0.1, 0.6],
            cost: 0.0,
            u: vec![0.0, 0.0],
            v: vec![0.0, 0.0],
            pivots: 0,
        };
        assert!(verify(&a, &b, &c, &fake, 1e-12)
            .unwrap_err()
            .contains("negative"));
    }
}
