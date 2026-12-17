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
//! **Derived from LEMON.** The pivot is a Rust translation of parts of
//! `lemon/network_simplex.h` (class `NetworkSimplex`) of the LEMON graph
//! library 1.3.1, Copyright (C) 2003-2013 Egervary Jeno Kombinatorikus
//! Optimalizalasi Kutatocsoport (Egervary Research Group on Combinatorial
//! Optimization, EGRES), distributed under the Boost Software License 1.0;
//! the notice and the licence text are in `THIRD_PARTY_LICENSES.md`.
//! `NetworkSimplex::update_tree_structure` follows `updateTreeStructure`,
//! `find_leaving_arc` follows `findLeavingArc` (specialised to uncapacitated
//! arcs), `change_flow` the flow update of `changeFlow`, `update_potential`
//! `updatePotential` (its double-double branch is new), the walk to `join` in
//! `certify` `findJoinNode`, and `find_entering_arc` the scan of
//! `BlockSearchPivotRule::findEnteringArc` (block size `max(√arcs, 10)`,
//! restarting at `next_arc`), with LEMON's tree arrays (`parent`, `pred`,
//! `pred_dir`, `thread`, `rev_thread`, `succ_num`, `last_succ`,
//! `dirty_revs`) and its direction constants. The feasible start,
//! the integer masses, the cycle sums that certify pivots, the double-double
//! potentials, the full pass and the diagonal matching are not from LEMON. The file has no external dependencies.
//!
//! Pivot decisions use relative error bounds. Costs are only
//! compared with costs, sums of costs and their own rounding, so multiplying
//! every cost by `k` changes nothing but the rounding of `kC` (see the last
//! paragraph of **Reduced-cost checks**).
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
//! **Reduced-cost checks.** The potentials `π` are updated incrementally and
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
//! costs to that precision. Extreme costs are scaled by powers of two.
//! If a priced sum, a cycle check or a returned value exceeds the floating-point
//! range, the solver returns [`OtError::Unrepresentable`]. Scaling the costs by `k` (all of `kC`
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
//! (`NetworkSimplex::find_leaving_arc`), which keeps it one. Flows are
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
//! Optimality is certified in tests through LP duality
//! ([`crate::certificate::verify`]).
//!
//! Complexity: empirically `O((n+m) · nm)` pivots in the worst case, typically
//! far fewer; fine for `n, m ≲ 5·10³` in the browser (dense arc list of `nm`).

use crate::util::{check_balanced, check_cost, check_weights};
use crate::OtError;

mod assignment;
pub(crate) mod scale;
use scale::finite;

/// Options for the exact solver.
#[derive(Clone, Debug, Default)]
pub struct EmdOptions {
    /// Maximum number of simplex pivots. The default `0` selects
    /// `max(1000, 100 · (n + m) · max(n, m))`. Needing more pivots
    /// returns [`OtError::IterationLimit`].
    pub max_pivots: usize,
}

/// Exact OT solution.
#[derive(Clone, Debug)]
pub struct EmdResult {
    /// Dense optimal plan `P` (n×m, row-major). Has at most `n + m − 1` non-zeros.
    /// Its marginals are `a` and `b′ = b · Σa / Σb` up to integer rounding
    /// and balancing (see the module notes on integer masses).
    pub plan: Vec<f64>,
    /// Optimal cost `⟨P, C⟩`.
    pub cost: f64,
    /// Dual potential on sources (length n).
    pub u: Vec<f64>,
    /// Dual potential on targets (length m).
    pub v: Vec<f64>,
    /// Number of pivots performed (0 when the assignment path solved the
    /// problem, see [`emd`]).
    pub pivots: usize,
}

/// Exact OT solution with the plan given by its non-zero entries
/// ([`emd_sparse`]).
#[derive(Clone, Debug, Default)]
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
        let mut plan = memory_phase::capacity_repeat!(
            0.0,
            s.u.len().saturating_mul(s.v.len()),
            (s.u.len()) as u64 * (s.v.len()) as u64
        );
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

const DIR_UP: i8 = 1; // pred arc is (u → parent)
const DIR_DOWN: i8 = -1; // pred arc is (parent → u)
const NONE: usize = usize::MAX;
/// `2⁻¹⁰⁵`: the scale of the rounding of a double-double sum.
const EPS2: f64 = 1.0 / (1u128 << 105) as f64;

/// Solve exact OT between `a` (n) and `b` (m) for cost `C` (n×m).
///
/// `b` is rescaled to the mass of `a` if they differ within `MASS_TOL`;
/// larger mismatches are an error (use the unbalanced module instead).
/// Square problems up to `n = 512` whose masses are all equal (assignments)
/// are first solved by shortest augmenting paths (Jonker & Volgenant) and
/// returned with an exact certificate of optimality (`pivots` is then 0; see
/// the `assignment` module); the others, and any the certificate does not
/// hold for, go to the network simplex.
pub fn emd(a: &[f64], b: &[f64], cost: &[f64], opts: &EmdOptions) -> Result<EmdResult, OtError> {
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(11);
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
    #[cfg(target_arch = "wasm32")]
    memory_phase::set(11);
    let mut solver = EmdSolver::new();
    solver.solve(a, b, cost, opts)?;
    Ok(solver.out)
}

/// [`emd_sparse`] with buffers kept between solves: once they have the size,
/// solving square problems with equal masses up to `n = 512` (the assignment
/// path) allocates nothing. The result lives in the solver until the next
/// solve.
#[derive(Clone, Debug, Default)]
pub struct EmdSolver {
    work: assignment::Work,
    scaled: Vec<f64>,
    out: EmdSparse,
}

impl EmdSolver {
    /// A solver with empty buffers.
    pub const fn new() -> Self {
        Self {
            work: assignment::Work::new(),
            scaled: Vec::new(),
            out: EmdSparse {
                support: Vec::new(),
                mass: Vec::new(),
                cost: 0.0,
                u: Vec::new(),
                v: Vec::new(),
                pivots: 0,
            },
        }
    }

    /// Solve as [`emd_sparse`] does; the result is valid until the next call.
    pub fn solve(
        &mut self,
        a: &[f64],
        b: &[f64],
        cost: &[f64],
        opts: &EmdOptions,
    ) -> Result<&EmdSparse, OtError> {
        let n = a.len();
        let m = b.len();
        let (sa, equal_a) = weights(a, "a")?;
        let (sb, equal_b) = weights(b, "b")?;
        check_balanced(sa, sb)?;
        let scale = sa / sb;
        let w = a[0];
        // Keep the dense scratch only for repeated small assignments.
        let mut scratch = Vec::new();
        let assignment = n == m && n <= ASSIGNMENT_MAX && cost.len() == n * m;
        let (cost, k) = scale::costs(
            cost,
            if assignment {
                &mut self.scaled
            } else {
                &mut scratch
            },
        );
        // In a matrix spanning almost the entire exponent range, a smaller
        // shift may have been necessary. Keep Dijkstra's prices in range.
        if assignment
            && !cost
                .iter()
                .any(|x| x.is_finite() && x.abs() >= 2f64.powi(900))
            && w > 0.0
            && equal_a
            && equal_b
            && b[0] * scale == w
        {
            match self.work.solve_with::<false>(n, cost, w, k, &mut self.out) {
                assignment::Outcome::Solved => return Ok(&self.out),
                assignment::Outcome::OutOfRange => return Err(scale::RANGE),
                assignment::Outcome::NonFinite => return Err(OtError::InvalidCost),
                assignment::Outcome::Declined => {}
            }
        }
        check_cost(cost, n, m)?;
        let b_scaled: Vec<f64> = memory_phase::capacity_collect!(b.iter().map(|&x| x * scale));
        let mut ns = NetworkSimplex::new(n, m, cost, opts);
        ns.init(a, &b_scaled)?;
        ns.solve()?;
        self.out = ns.extract(k)?;
        Ok(&self.out)
    }
}

/// [`check_weights`], and whether every weight equals the first.
fn weights(w: &[f64], what: &'static str) -> Result<(f64, bool), OtError> {
    let sum = check_weights(w, what)?;
    Ok((sum, w.iter().all(|&x| x == w[0])))
}

/// Largest `n` for which square problems with equal masses are solved as
/// assignments first (the `assignment` module). Measured in wasm (Node 24)
/// against the simplex on squared distances between random points in the
/// plane and in space, three point sets of each: 1.3–6.8× faster from n = 16
/// to 512, 1.3–2.2× at n = 768, then 0.64–1.7× at n = 1024–2048 depending on
/// the points (0.89× and 0.67× on the size sweep's points at 1024 and 2048).
/// On uniform random and on integer costs (0–999) it is 3.4–6.4× faster at
/// n = 1024–2048.
const ASSIGNMENT_MAX: usize = 512;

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
pub(crate) fn diagonal_matching(
    n: usize,
    m: usize,
    cost: &[f64],
    opts: &EmdOptions,
) -> Result<EmdSparse, OtError> {
    let (rows, cols) = (n + 1, m + 1);
    let mut a = memory_phase::capacity_repeat!(1.0, rows, (rows) as u64);
    a[n] = m as f64;
    let mut b = memory_phase::capacity_repeat!(1.0, cols, (cols) as u64);
    b[m] = n as f64;
    let mut scratch = Vec::new();
    let (cost, k) = scale::costs(cost, &mut scratch);
    let mut ns = NetworkSimplex::new(rows, cols, cost, opts);
    for i in 0..n {
        let ci = cost[i * cols + m];
        for j in 0..m {
            if cost[i * cols + j] >= finite(ci + cost[n * cols + j])? {
                ns.price[i * cols + j] = f64::INFINITY;
            }
        }
    }
    ns.init_diagonal(&a, &b)?;
    ns.solve()?;
    ns.extract(k)
}

/// The initial forest has fewer than n + m edges. Prepend the two
/// incident links of each edge to visit neighbours in reverse insertion
/// order, with two allocations for the entire forest.
struct Forest {
    head: Vec<usize>,
    links: Vec<(usize, f64, usize)>,
}

impl Forest {
    fn new(nodes: usize) -> Self {
        Self {
            head: memory_phase::capacity_repeat!(NONE, nodes, nodes as u64),
            links: memory_phase::capacity_vec!(2 * nodes, 2 * nodes as u64),
        }
    }

    fn add(&mut self, u: usize, v: usize, arc: usize, flow: f64) {
        for w in [u, v] {
            let next = self.head[w];
            self.head[w] = self.links.len();
            self.links.push((arc, flow, next));
        }
    }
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

    /// Integer flow on the arc `pred[u]`, indexed by its child u.
    /// Arcs outside the tree have zero flow.
    flow: Vec<f64>,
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
        // `cost` is n × m (its callers check that in u64): its length is the
        // arc count, which `n * m` in a 32-bit usize could wrap
        debug_assert_eq!(n.checked_mul(m), Some(cost.len()));
        let arc_num = cost.len();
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
            flow: memory_phase::capacity_repeat!(0.0, node_num, node_num as u64),
            price: cost.to_vec(),
            unit: Unit::Pow2(0),
            active: memory_phase::capacity_repeat!(false, node_num, (node_num) as u64),
            pi: memory_phase::capacity_repeat!(0.0, node_num + 1, (node_num) as u64 + 1u64),
            pi_lo: memory_phase::capacity_repeat!(0.0, node_num + 1, (node_num) as u64 + 1u64),
            accurate: false,
            parent: memory_phase::capacity_repeat!(NONE, node_num + 1, (node_num) as u64 + 1u64),
            pred: memory_phase::capacity_repeat!(NONE, node_num + 1, (node_num) as u64 + 1u64),
            pred_dir: memory_phase::capacity_repeat!(0, node_num + 1, (node_num) as u64 + 1u64),
            thread: memory_phase::capacity_repeat!(0, node_num + 1, (node_num) as u64 + 1u64),
            rev_thread: memory_phase::capacity_repeat!(0, node_num + 1, (node_num) as u64 + 1u64),
            succ_num: memory_phase::capacity_repeat!(0, node_num + 1, (node_num) as u64 + 1u64),
            last_succ: memory_phase::capacity_repeat!(0, node_num + 1, (node_num) as u64 + 1u64),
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
    fn init(&mut self, a: &[f64], b: &[f64]) -> Result<(), OtError> {
        let (n, m) = (self.n, self.m);
        let (qa, mut qb) = self.masses(a, b);
        // Greedy allocation: each row to its cheapest columns with demand left.
        let mut closed: Vec<f64> = memory_phase::capacity_collect!(qb
            .iter()
            .map(|&q| if q > 0.0 { 0.0 } else { f64::INFINITY }));
        let mut adj = Forest::new(self.node_num);
        for i in 0..n {
            let mut rem = qa[i];
            while rem > 0.0 {
                let j = cheapest(&self.price[i * m..(i + 1) * m], &closed);
                let x = rem.min(qb[j]);
                let e = i * m + j;
                adj.add(i, n + j, e, x);
                rem -= x;
                qb[j] -= x;
                if qb[j] == 0.0 {
                    closed[j] = f64::INFINITY;
                }
            }
        }
        self.build_tree(&adj)
    }

    /// The diagram start: every point to the other side's diagonal.
    fn init_diagonal(&mut self, a: &[f64], b: &[f64]) -> Result<(), OtError> {
        let (n, m) = (self.n, self.m);
        let (qa, qb) = self.masses(a, b);
        let mut adj = Forest::new(self.node_num);
        let mut put = |i: usize, j: usize, x: f64| {
            let e = i * m + j;
            adj.add(i, n + j, e, x);
        };
        for i in 0..n - 1 {
            put(i, m - 1, qa[i]);
        }
        for j in 0..m - 1 {
            put(n - 1, j, qb[j]);
        }
        self.build_tree(&adj)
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
    fn build_tree(&mut self, adj: &Forest) -> Result<(), OtError> {
        let (n, m, root) = (self.n, self.m, self.root);
        let mut seen = memory_phase::capacity_repeat!(false, self.node_num, (self.node_num) as u64);
        let mut order =
            memory_phase::capacity_vec!(self.node_num + 1, (self.node_num) as u64 + 1u64);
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
                let mut link = adj.head[u];
                while link != NONE {
                    let (e, flow, next) = adj.links[link];
                    link = next;
                    let (w, dir) = if u < n {
                        (n + e % m, DIR_DOWN)
                    } else {
                        (e / m, DIR_UP)
                    };
                    if !seen[w] {
                        seen[w] = true;
                        self.set_tree_arc(w, u, e, dir);
                        self.flow[w] = flow;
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
        let mut pos =
            memory_phase::capacity_repeat!(0, self.node_num + 1, (self.node_num) as u64 + 1u64);
        for (k, &u) in order.iter().enumerate() {
            pos[u] = k;
        }
        for &u in &order {
            self.last_succ[u] = order[pos[u] + self.succ_num[u] - 1];
        }
        self.parent[root] = NONE;
        self.pred[root] = NONE;
        self.refresh_potentials()?;
        Ok(())
    }

    fn set_tree_arc(&mut self, u: usize, parent: usize, e: usize, dir: i8) {
        self.parent[u] = parent;
        self.pred[u] = e;
        self.pred_dir[u] = dir;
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
    /// The second result records whether every path sum was exact.
    fn refresh_potentials(&mut self) -> Result<(f64, bool), OtError> {
        let mut exact = true;
        let root = self.root;
        self.pi[root] = 0.0;
        self.pi_lo[root] = 0.0;
        let (mut err, mut bound) = (
            memory_phase::capacity_repeat!(0.0, self.node_num + 1, (self.node_num) as u64 + 1u64),
            0.0_f64,
        );
        let mut u = self.thread[root];
        while u != root {
            let p = self.parent[u];
            let x = -(self.pred_dir[u] as f64) * self.arc_cost(self.pred[u]);
            let (s, t) = two_sum(self.pi[p], x);
            let (hi, lo) = two_sum(s, self.pi_lo[p] + t);
            (self.pi[u], self.pi_lo[u]) = finite_parts(hi, lo)?;
            exact &= t == 0.0;
            err[u] = finite(err[p] + EPS2 * (self.pi[p].abs() + hi.abs()))?;
            bound = bound.max(err[u]);
            u = self.thread[u];
        }
        Ok((bound, exact))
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

    /// Solve: block search with a sign check before each pivot; when a pass finds no
    /// candidate, a full pass with fresh potentials; stop when that pivots on
    /// nothing.
    fn solve(&mut self) -> Result<(), OtError> {
        loop {
            while self.find_entering_arc()? {
                if self.certify()? {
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
    fn find_entering_arc(&mut self) -> Result<bool, OtError> {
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
                    let k = first_equal(price, pit, |c, p| c + pi_i - p == seg).unwrap_or(0);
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
            return Ok(false);
        }
        finite(min)?;
        self.in_arc = found;
        self.next_arc = e;
        Ok(true)
    }

    /// Sum the entering arc's reduced cost over its cycle: its cost, then
    /// `−dir_w · C(pred_w)` up the source's tree path and `+dir_w · C(pred_w)`
    /// up the target's, to the node where they meet (`join`), accumulated
    /// with error-free sums (`hi + lo`). With `L` terms, the computed sum is
    /// within `2⁻⁵³ |sum| + L² 2⁻¹⁰⁶ Σ|C|` of the exact one, so it is
    /// certainly negative when below `−L² 2⁻¹⁰⁵ Σ|C|`; that is the test.
    fn certify(&mut self) -> Result<bool, OtError> {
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
        Ok(finite(hi + lo)? < -finite((len * len * EPS2) * abs)?)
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
        let (bound, exact) = self.refresh_potentials()?;
        let slack = 2.0 * bound;
        let (n, m) = (self.n, self.m);
        let rel = 1.0 / (1u64 << 51) as f64;
        // Until the first pivot the tree is unchanged. Check
        // candidates as we find them. After that point, keep the original
        // scan order and snapshot of candidates for the remaining pivots.
        let mut cands = Vec::new();
        for i in 0..n {
            let pi_i = self.pi[i];
            for j in 0..m {
                let (c, pj) = (self.price[i * m + j], self.pi[n + j]);
                if c == f64::INFINITY {
                    continue;
                }
                let rc = finite(c + pi_i - pj)?;
                let bound = finite(rel * (c.abs() + pi_i.abs() + pj.abs()) + slack)?;
                if rc < bound {
                    let e = i * m + j;
                    if cands.is_empty() {
                        // With exact path sums, a zero reduced cost can
                        // never improve. Check the addition's low part too.
                        if exact && c + pi_i == pj && two_sum(c, pi_i).1 == 0.0 {
                            continue;
                        }
                        self.in_arc = e;
                        if !self.certify()? {
                            continue;
                        }
                    }
                    cands.push(e);
                }
            }
        }
        let mut pivoted = false;
        for e in cands {
            self.in_arc = e;
            if !pivoted || (self.price[e] < f64::INFINITY && self.certify()?) {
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
                let d = self.flow[u];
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
                let d = self.flow[u];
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
            let join = self.join;
            let mut u = self.arc_source(self.in_arc);
            while u != join {
                self.flow[u] -= (self.pred_dir[u] as f64) * val;
                u = self.parent[u];
            }
            let mut u = self.arc_target(self.in_arc);
            while u != join {
                self.flow[u] += (self.pred_dir[u] as f64) * val;
                u = self.parent[u];
            }
        }
    }

    /// The entering arc joins the tree, the leaving arc drops to its lower
    /// bound (its flow is exactly 0: flows are integers).
    fn exchange_arcs(&mut self) {
        self.price[self.in_arc] = f64::INFINITY;
        let e_out = self.pred[self.u_out];
        #[cfg(test)]
        assert_eq!(self.flow[self.u_out], 0.0, "leaving arc {e_out} keeps flow");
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
                self.flow[u] = self.flow[p];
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

        // The entering arc carried no flow before this pivot. After the
        // reversal all other flows have followed their predecessor arcs.
        self.flow[u_in] = self.delta;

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
    fn update_potential(&mut self) -> Result<(), OtError> {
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
                let (hi, lo) = two_sum(h, l + self.pi_lo[u] + sl);
                (self.pi[u], self.pi_lo[u]) = finite_parts(hi, lo)?;
                u = self.thread[u];
            }
        } else {
            let sigma = self.pi[v_in] - self.pi[u_in] - c;
            while u != end {
                self.pi[u] = finite(self.pi[u] + sigma)?;
                u = self.thread[u];
            }
        }
        Ok(())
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
        self.update_potential()?;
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
                let f = self.flow[v];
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
    fn extract(&self, shift: i32) -> Result<EmdSparse, OtError> {
        // The terminating full pass already refreshed every potential.
        let (n, m, cost) = (self.n, self.m, self.cost);
        // arcs off the tree are at their lower bound 0: the flow is on tree arcs
        let mut support: Vec<usize> = memory_phase::capacity_collect!(
            (0..self.node_num).filter(|&u| self.pred[u] < self.arc_num && self.flow[u] > 0.0)
        );
        support.sort_unstable_by_key(|&u| self.pred[u]);
        let mass: Vec<f64> =
            memory_phase::capacity_collect!(support.iter().map(|&u| self.unit.mass(self.flow[u])));
        for u in &mut support {
            *u = self.pred[*u];
        }
        // Duals: reduced cost C_ij + π_i − π_j ≥ 0 ⇒ u_i = −π_i, v_j = π_j.
        let mut u: Vec<f64> = memory_phase::capacity_collect!((0..n).map(|i| -self.pi[i]));
        let mut v: Vec<f64> = memory_phase::capacity_collect!((0..m).map(|j| self.pi[n + j]));
        for j in (0..m).filter(|&j| !self.active[n + j]) {
            v[j] = (0..n)
                .filter(|&i| self.active[i])
                .map(|i| cost[i * m + j] - u[i])
                .try_fold(f64::INFINITY, |best, x| finite(x).map(|x| best.min(x)))?;
        }
        for i in (0..n).filter(|&i| !self.active[i]) {
            u[i] = (0..m)
                .map(|j| cost[i * m + j] - v[j])
                .try_fold(f64::INFINITY, |best, x| finite(x).map(|x| best.min(x)))?;
        }
        let mut out = EmdSparse {
            support,
            mass,
            cost: 0.0,
            u,
            v,
            pivots: self.pivots,
        };
        scale::finish(&mut out, cost, shift)?;
        Ok(out)
    }
}

#[inline]
fn finite_parts(hi: f64, lo: f64) -> Result<(f64, f64), OtError> {
    (hi.is_finite() && lo.is_finite())
        .then_some((hi, lo))
        .ok_or(scale::RANGE)
}

// AArch64 has a vector minimum that ignores a single NaN, just as
// the comparison does when the running minimum starts at infinity.
// On WebAssembly the comparison vectorises without extra NaN handling.
#[inline]
fn lane_min(best: f64, value: f64) -> f64 {
    lane_min_with(best, value, cfg!(target_arch = "aarch64"))
}

// Keep both implementations testable on each host. The production choice is constant.
#[inline(always)]
fn lane_min_with(best: f64, value: f64, native_min: bool) -> f64 {
    if native_min {
        best.min(value)
    } else if value < best {
        value
    } else {
        best
    }
}

/// Masked arcs carry +∞. Make any non-finite value on a priced arc win
/// the minimum, so the block search reports it before selecting a pivot.
#[inline]
fn priced(c: f64, value: f64) -> f64 {
    if (c != f64::INFINITY) & !value.is_finite() {
        f64::NEG_INFINITY
    } else {
        value
    }
}

/// `min_k price_k + pi_i − pit_k` over a row segment, sixteen lanes, branch-free
/// (`price` is `+∞` on tree arcs, so they never win).
#[inline]
fn segment_min(price: &[f64], pi_i: f64, pit: &[f64]) -> f64 {
    let pit = &pit[..price.len()];
    let mut mn = [f64::INFINITY; 16];
    let mut cc = price.chunks_exact(16);
    let mut pc = pit.chunks_exact(16);
    for (c, p) in (&mut cc).zip(&mut pc) {
        for l in 0..16 {
            let v = priced(c[l], c[l] + pi_i - p[l]);
            mn[l] = lane_min(mn[l], v);
        }
    }
    for lane in 0..4 {
        for group in 1..4 {
            let v = mn[4 * group + lane];
            mn[lane] = lane_min(mn[lane], v);
        }
    }
    let lo = if mn[1] < mn[0] { mn[1] } else { mn[0] };
    let hi = if mn[3] < mn[2] { mn[3] } else { mn[2] };
    let mut out = if hi < lo { hi } else { lo };
    for (&c, &p) in cc.remainder().iter().zip(pc.remainder()) {
        let v = priced(c, c + pi_i - p);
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
        let k: Vec<f64> = memory_phase::capacity_collect!(q.iter().map(|&x| (x / w).round()));
        k.iter().zip(q).all(|(&k, &x)| k * w == x).then_some(k)
    };
    if let (Some(ka), Some(kb)) = (whole(a), whole(b)) {
        let s: f64 = ka.iter().sum();
        if s == kb.iter().sum::<f64>() && s <= 2f64.powi(52) {
            return (Unit::Mass(w), ka, kb);
        }
    }
    let k = 51 - exponent(a.iter().sum());
    let mut qa: Vec<f64> = memory_phase::capacity_collect!(a.iter().map(|&x| scale2(x, k).round()));
    let mut qb: Vec<f64> = memory_phase::capacity_collect!(b.iter().map(|&x| scale2(x, k).round()));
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
    let mut mn = [f64::INFINITY; 16];
    let mut cc = price.chunks_exact(16);
    let mut pc = pit.chunks_exact(16);
    let mut lc = plo.chunks_exact(16);
    for ((c, p), l) in (&mut cc).zip(&mut pc).zip(&mut lc) {
        for k in 0..16 {
            let v = priced(c[k], c[k] + (pi_i - p[k]) + (lo_i - l[k]));
            mn[k] = lane_min(mn[k], v);
        }
    }
    for lane in 0..4 {
        for group in 1..4 {
            let v = mn[4 * group + lane];
            mn[lane] = lane_min(mn[lane], v);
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
        let v = priced(c, c + (pi_i - p) + (lo_i - l));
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
            mn[l] = lane_min(mn[l], v);
        }
    }
    let mut best = mn[0].min(mn[1]).min(mn[2].min(mn[3]));
    for (&p, &c) in pc.remainder().iter().zip(cc.remainder()) {
        best = best.min(p + c);
    }
    assert!(best < f64::INFINITY, "a row with mass and no open column");
    first_equal(price, closed, |p, c| p + c == best).unwrap()
}

/// Inspect four costs at a time, resolving ties in the original arc order.
#[inline]
fn first_equal(x: &[f64], y: &[f64], hit: impl Fn(f64, f64) -> bool) -> Option<usize> {
    let mut left = x.chunks_exact(4);
    let mut right = y.chunks_exact(4);
    for (i, (a, b)) in (&mut left).zip(&mut right).enumerate() {
        if hit(a[0], b[0]) | hit(a[1], b[1]) | hit(a[2], b[2]) | hit(a[3], b[3]) {
            return (0..4).find(|&j| hit(a[j], b[j])).map(|j| 4 * i + j);
        }
    }
    let tail = left.remainder();
    tail.iter()
        .zip(right.remainder())
        .position(|(&a, &b)| hit(a, b))
        .map(|j| x.len() - tail.len() + j)
}

/// `x + y` as `(s, e)` with `s + e = x + y` exactly (Knuth's TwoSum).
#[inline]
fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let s = x + y;
    let t = s - x;
    (s, (x - (s - t)) + (y - t))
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

/// `⌊log₂ x⌋` for a positive finite `x` (subnormals included).
pub(crate) fn exponent(x: f64) -> i32 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e == 0 {
        63 - bits.leading_zeros() as i32 - 1074
    } else {
        e - 1023
    }
}

/// `x · 2^k`, exact while the result is normal, for any `k` the masses need.
pub(crate) fn scale2(mut x: f64, mut k: i32) -> f64 {
    if k == 0 {
        return x;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// [`crate::certificate::verify`] of `r`, with its message as the error.
    pub(crate) fn verify(
        a: &[f64],
        b: &[f64],
        c: &[f64],
        r: &EmdResult,
        tol: f64,
    ) -> Result<(), String> {
        crate::certificate::verify(a, b, c, r, tol).map_err(|e| e.to_string())
    }

    /// LP duality certificate (fails the test with the verifier's message).
    pub(crate) fn certify(a: &[f64], b: &[f64], c: &[f64], r: &EmdResult, tol: f64) {
        assert_eq!(verify(a, b, c, r, tol), Ok(()));
    }

    #[test]
    fn pricing_minima_agree_with_scalar_comparisons() {
        for native_min in [false, true] {
            let mut best = f64::INFINITY;
            for value in [f64::NAN, 3., 4., -2., -2., f64::NAN, f64::NEG_INFINITY] {
                let expected = if value < best { value } else { best };
                best = lane_min_with(best, value, native_min);
                assert_eq!(best, expected);
            }
        }
    }

    #[test]
    fn block_minima_respect_the_first_tie_in_each_tail() {
        for n in 1..70 {
            let mut row = vec![2.0; n];
            let pi = vec![1.0; n];
            let lo = vec![0.0; n];
            for k in (0..n).rev() {
                row[k] = 0.5;
                let min = segment_min(&row, 0.0, &pi);
                assert_eq!(min, -0.5);
                assert_eq!(segment_min_dd(&row, 0.0, 0.0, &pi, &lo), min);
                assert_eq!(first_equal(&row, &pi, |x, y| x - y == min), Some(k));
                assert_eq!(cheapest(&row, &lo), k);
            }
        }
    }

    #[test]
    fn tree_flows_match_the_integer_marginals_after_each_pivot() {
        // Non-square, repeated costs, several components and zero masses.
        // Keep the exact supplies small enough that every sum is integral.
        for (n, m) in [(3, 7), (11, 6), (8, 9), (31, 17)] {
            for seed in 0..16 {
                let mut a = vec![0.; n];
                let mut b = vec![0.; m];
                for k in 0..(3 * n + m) {
                    a[(7 * k + seed) % (n - 1)] += 1.;
                    b[(11 * k + 2 * seed) % (m - 1)] += 1.;
                }
                let costs: Vec<_> = (0..n * m)
                    .map(|e| ((e * (e + seed) + 3 * seed) % 13) as f64 - 6.)
                    .collect();
                let mut ns = NetworkSimplex::new(n, m, &costs, &EmdOptions::default());
                ns.init(&a, &b).unwrap();
                let check = |ns: &NetworkSimplex<'_>| {
                    assert_eq!(ns.flow.len(), n + m);
                    let mut rows = vec![0.; n];
                    let mut cols = vec![0.; m];
                    for u in 0..n + m {
                        let e = ns.pred[u];
                        if e < n * m {
                            let x = ns.unit.mass(ns.flow[u]);
                            rows[e / m] += x;
                            cols[e % m] += x;
                        } else {
                            assert_eq!(ns.flow[u], 0.);
                        }
                    }
                    assert_eq!(rows, a);
                    assert_eq!(cols, b);
                };
                check(&ns);
                while ns.find_entering_arc().unwrap() {
                    assert!(ns.certify().unwrap());
                    ns.pivot().unwrap();
                    check(&ns);
                }
                ns.solve().unwrap();
                check(&ns);
                let r = EmdResult::from(ns.extract(0).unwrap());
                certify(&a, &b, &costs, &r, 1e-12);
            }
        }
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
            fallbacks += usize::from(assignment::assignment(n, &c, a[0]).is_none());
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
                let r = assignment::assignment(n, &c, a[0]).expect("certified");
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
        assert_eq!(integer_masses(&[0.5, 0.5], &[0.25, 0.25]).0, Unit::Pow2(51));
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
        ns.init(&a, &a).unwrap();
        ns.pi[2] = -1e9;
        ns.pi[3] = -1e9;
        ns.solve().unwrap();
        let r = EmdResult::from(ns.extract(0).unwrap());
        assert_eq!((r.cost, r.pivots), (1.5, 2));
        certify(&a, &a, &c, &r, 1e-12);
        // Improvements that are not: arcs that only look improving fail their
        // cycle sums, are set aside, and the solve ends without a pivot.
        ns.pi[2] = 1e9;
        ns.pi[3] = 1e9;
        ns.solve().unwrap();
        assert_eq!((ns.extract(0).unwrap().cost, ns.pivots), (1.5, 2));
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
        // consistent plan and cost but wrong potentials: a Combined complementary slackness and dual feasibility error exceeds tolerance
        let mut bad = r.clone();
        bad.u = vec![-100.0; 2];
        assert!(verify(&a, &b, &c, &bad, 1e-12).unwrap_err().contains(
            "Combined complementary slackness and dual feasibility error exceeds tolerance"
        ));
        let mut bad = r.clone();
        bad.plan[3] = -0.5;
        bad.plan[2] += 0.5; // keep... marginals broken anyway; negativity is checked after marginals
        assert!(verify(&a, &b, &c, &bad, 1e-12).is_err());
        let mut bad = r.clone();
        bad.u.pop();
        assert_eq!(
            verify(&a, &b, &c, &bad, 1e-12).unwrap_err(),
            "u: expected length 2, got 1"
        );
        let mut bad = r.clone();
        bad.v[1] = f64::NAN;
        assert_eq!(
            verify(&a, &b, &c, &bad, 1e-12).unwrap_err(),
            "potential v contains a non-finite entry"
        );
    }

    /// NaN fails every `<` and `>=` comparison, so a verifier written as
    /// "return Err if x >= tol" accepts an all-NaN certificate. Every
    /// non-finite input, and a tolerance that would waive the checks, must be
    /// a rejection with a message that names the culprit.
    #[test]
    fn verify_fails_closed_on_non_finite_values() {
        let a = [0.4, 0.6];
        let b = [0.5, 0.5];
        let c = [1.0, 3.0, 2.0, 1.0];
        let r = emd(&a, &b, &c, &EmdOptions::default()).unwrap();
        assert!(verify(&a, &b, &c, &r, 1e-12).is_ok());

        // the exact case from the pre-production audit: one all-NaN "result"
        let nan = EmdResult {
            plan: vec![f64::NAN],
            cost: f64::NAN,
            u: vec![f64::NAN],
            v: vec![f64::NAN],
            pivots: 0,
        };
        assert!(verify(&[1.0], &[1.0], &[0.0], &nan, 1e-9)
            .unwrap_err()
            .contains("plan"));

        for bad_value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad = r.clone();
            bad.plan[0] = bad_value;
            assert!(verify(&a, &b, &c, &bad, 1e-12)
                .unwrap_err()
                .contains("plan"));
            let mut bad = r.clone();
            bad.u[1] = bad_value;
            assert!(verify(&a, &b, &c, &bad, 1e-12)
                .unwrap_err()
                .contains("potential u"));
            let mut bad = r.clone();
            bad.v[0] = bad_value;
            assert!(verify(&a, &b, &c, &bad, 1e-12)
                .unwrap_err()
                .contains("potential v"));
            let mut bad = r.clone();
            bad.cost = bad_value;
            assert!(verify(&a, &b, &c, &bad, 1e-12)
                .unwrap_err()
                .contains("reported cost"));
            let mut cc = c;
            cc[2] = bad_value;
            assert!(verify(&a, &b, &cc, &r, 1e-12)
                .unwrap_err()
                .contains("M: cost matrix must be finite"));
            assert!(verify(&[bad_value, 0.6], &b, &c, &r, 1e-12)
                .unwrap_err()
                .starts_with("a: weights"));
            assert!(verify(&a, &[0.5, bad_value], &c, &r, 1e-12)
                .unwrap_err()
                .starts_with("b: weights"));
            // a non-finite tolerance would waive every check
            assert!(verify(&a, &b, &c, &r, bad_value)
                .unwrap_err()
                .starts_with("tol must be finite"));
        }
        // zero-mass or negative weights make the mass ratio meaningless
        assert!(verify(&a, &[0.0, 0.0], &c, &r, 1e-12)
            .unwrap_err()
            .starts_with("b: weights"));
        assert!(verify(&[-0.4, 0.6], &b, &c, &r, 1e-12)
            .unwrap_err()
            .starts_with("a: weights"));
        assert!(verify(&a, &b, &c, &r, -1e-12)
            .unwrap_err()
            .starts_with("tol must be finite"));
        // the consequence the audit cared about: a zero plan for positive
        // marginals must not pass under a NaN tolerance
        let mut zero = r.clone();
        zero.plan = vec![0.0; 4];
        assert!(verify(&a, &b, &c, &zero, f64::NAN).is_err());
        // masses beyond the solver's tolerance are not rescaled into another problem
        assert!(verify(&a, &[1.0, 1.0], &c, &r, 1e-12)
            .unwrap_err()
            .starts_with("balanced OT needs equal mass"));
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
        assert!(verify(&a, &a, &c, &swapped, 1e-9).unwrap_err().starts_with(
            "Combined complementary slackness and dual feasibility error exceeds tolerance"
        ));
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
        assert!(verify(&a, &a, &c, &swapped, 1e-9).unwrap_err().starts_with(
            "Combined complementary slackness and dual feasibility error exceeds tolerance"
        ));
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
                let r =
                    EmdResult::from(diagonal_matching(n, m, &c, &EmdOptions::default()).unwrap());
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

#[cfg(test)]
mod range_tests {
    use super::*;

    #[test]
    fn only_masked_arcs_may_price_at_infinity() {
        let a = [0.25, 0.75];
        let b = [0.75, 0.25];
        let c = [1.0, f64::MAX, 0.5, 1.0];
        let mut ns = NetworkSimplex::new(2, 2, &c, &EmdOptions::default());
        ns.init(&a, &b).unwrap();
        ns.pi[0] = f64::MAX;
        assert_eq!(ns.find_entering_arc(), Err(scale::RANGE));
        assert_eq!(ns.solve(), Err(scale::RANGE));
        ns.accurate = true;
        assert_eq!(ns.find_entering_arc(), Err(scale::RANGE));
        ns.price[1] = f64::NAN;
        assert_eq!(ns.full_pass(), Err(scale::RANGE));
        ns.in_arc = 1;
        let bad = [1e308, 1e308, -1e308, 1e308];
        ns.cost = &bad;
        assert_eq!(ns.certify(), Err(scale::RANGE));
        assert_eq!(ns.refresh_potentials(), Err(scale::RANGE));
    }

    #[test]
    fn reject_overflow_during_tree_construction_and_extraction() {
        let opts = EmdOptions::default();
        let tiny = f64::from_bits(1);
        // A subnormal on the unused arc prevents any lossless downshift.
        let a = [0.25, 0.75];
        let b = [0.75, 0.25];
        let c = [-1e308, tiny, 1e308, 0.0];
        assert_eq!(emd(&a, &b, &c, &opts).unwrap_err(), scale::RANGE);
        let c = [tiny, 1e308, 1e308, 0.0];
        assert_eq!(
            diagonal_matching(1, 1, &c, &opts).unwrap_err(),
            scale::RANGE
        );
        // The path between two points on the same side also needs a
        // representable difference, even when the pruning sums are finite.
        let c = [tiny, 1e308, tiny, -1e308, 0.0, 0.0];
        assert_eq!(
            diagonal_matching(2, 1, &c, &opts).unwrap_err(),
            scale::RANGE
        );

        // Neither an empty column nor an empty row may hide a nonfinite
        // dual candidate behind a smaller finite value.
        let c = [8.5e307, tiny, 0.0, 1e308];
        let mut ns = NetworkSimplex::new(2, 2, &c, &opts);
        ns.init(&a, &[1.0, 0.0]).unwrap();
        assert_eq!(ns.extract(0).unwrap_err(), scale::RANGE);
        let c = [-1e308, tiny, 1e308, 0.0];
        let mut ns = NetworkSimplex::new(2, 2, &c, &opts);
        ns.init(&[1.0, 0.0], &b).unwrap();
        assert_eq!(ns.extract(0).unwrap_err(), scale::RANGE);
    }

    #[test]
    fn reject_overflow_in_bounds_and_cycle_sums() {
        let opts = EmdOptions::default();
        let a = [0.25, 0.75];
        let b = [0.75, 0.25];
        // A finite negative reduced cost but an overflowing sum of
        // absolute costs in its certificate, in either search pass.
        let c = [5e307, 6e307, 5e307, 7e307];
        let mut ns = NetworkSimplex::new(2, 2, &c, &opts);
        ns.init(&a, &b).unwrap();
        assert_eq!(ns.solve(), Err(scale::RANGE));
        assert_eq!(ns.full_pass(), Err(scale::RANGE));
        ns.price[1] = 1.2e308;
        assert_eq!(ns.full_pass(), Err(scale::RANGE));
        let bad = [9e307, 1.1e308, 0.0, 0.0];
        ns.cost = &bad;
        assert_eq!(ns.full_pass(), Err(scale::RANGE));

        // After a certified first pivot, recompute the second cycle on
        // the new tree. Its absolute sum exceeds the floating-point range.
        let c = [4e307, 4e307, 6e307, 4e307, 5e307, 7e307];
        let mut ns = NetworkSimplex::new(2, 3, &c, &opts);
        ns.init(&[0.125, 0.875], &[0.5, 0.25, 0.25]).unwrap();
        assert_eq!(ns.full_pass(), Err(scale::RANGE));
        assert_eq!(ns.pivots, 1);
    }

    #[test]
    fn reject_nonfinite_potential_updates_in_both_modes() {
        let c = [0.5, 0.6, 0.5, 0.7];
        for accurate in [false, true] {
            let mut ns = NetworkSimplex::new(2, 2, &c, &EmdOptions::default());
            ns.init(&[0.25, 0.75], &[0.75, 0.25]).unwrap();
            ns.in_arc = 1;
            assert!(ns.certify().unwrap());
            // Exercise the update in isolation with opposite extreme
            // potentials on the two ends of the entering arc.
            ns.pi[0] = f64::MAX;
            ns.pi[3] = -f64::MAX;
            ns.accurate = accurate;
            assert_eq!(ns.pivot(), Err(scale::RANGE));
        }
    }

    #[test]
    fn extreme_diagonal_and_unpriced_pairs() {
        let inf = f64::INFINITY;
        let c = [1e308, 1.2e308, 1.2e308, 0.0];
        let r = diagonal_matching(1, 1, &c, &EmdOptions::default()).unwrap();
        assert_eq!((r.support, r.cost), (vec![0, 3], 1e308));
        let c = [inf, 5e307, 5e307, 0.0];
        let r = diagonal_matching(1, 1, &c, &EmdOptions::default()).unwrap();
        assert_eq!((r.support, r.cost), (vec![1, 2], 1e308));
    }

    #[test]
    fn mass_and_cost_use_independent_units() {
        for (w, c) in [(1e308, 1e-308), (1e-308, 1e308)] {
            let r = emd(&[w], &[w], &[c], &EmdOptions::default()).unwrap();
            assert_eq!(r.cost, w * c);
            crate::certificate::verify(&[w], &[w], &[c], &r, 1e-9).unwrap();
        }
        let tiny = f64::from_bits(1);
        assert_eq!(
            emd(&[0.25], &[0.25], &[tiny], &EmdOptions::default()).unwrap_err(),
            scale::RANGE
        );
        let opts = EmdOptions::default();
        let r = emd(&[0.5, 0.5], &[1.0], &[-1e308, 1e308], &opts);
        assert_eq!(r.unwrap_err(), scale::RANGE);
    }
}
