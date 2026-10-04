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
//! (Kennington & Helgason 1980, *Algorithms for Network Programming* Ch. 5),
//! the **block search** pivot rule (Grigoriadis 1986), and an artificial root
//! node giving a trivial initial feasible basis.
//!
//! The tree-index bookkeeping follows the textbook scheme also used by the
//! LEMON graph library (Boost Software License 1.0 — permissive and
//! commercial-friendly); this file is an original Rust implementation, not a
//! translation, and has no external dependencies.
//!
//! **Pricing.** The block search scans arcs in row-major order. Each block
//! is split into contiguous row segments; a segment's minimum reduced cost
//! `C_ij + π_i − π_j` is a branch-free lane-wise min (it vectorises), and the
//! arc attaining it is searched for only when the segment improves on the
//! block's best so far. Tree arcs are excluded by reading costs from a
//! pricing copy that holds `+∞` for them. The entering arc is the same as a
//! scalar first-minimum scan's, so pivots and results are unchanged.
//!
//! **Exact final phase.** The main phase enters an arc only if its reduced
//! cost is below `−rel_tol · max C`, which keeps it from chasing rounding
//! noise but leaves improvements below that bound, and costs that are q-th
//! powers span many orders of magnitude (one far pair made the bound 10^6 at
//! `q = 3`). After it converges, the potentials are recomputed from the tree
//! (anchored so no artificial cost sits in them) and every arc whose reduced
//! cost is negative beyond the rounding of computing it is pivoted in, until
//! none is left (at most `4 (n + m)` pivots).
//!
//! Optimality is certified in tests through LP duality: the returned
//! potentials `(u, v)` satisfy `u_i + v_j ≤ C_ij` and `⟨a,u⟩ + ⟨b,v⟩ = ⟨P,C⟩`.
//!
//! Complexity: empirically `O((n+m) · nm)` pivots in the worst case, typically
//! far fewer; fine for `n, m ≲ 5·10³` in the browser (dense arc list of `nm`).

use crate::util::{check_balanced, check_cost, check_weights};
use crate::OtError;

/// Options for the exact solver.
#[derive(Clone, Debug)]
pub struct EmdOptions {
    /// Maximum number of simplex pivots (0 = automatic: `100 · (n+m) · max(n,m)`).
    pub max_pivots: usize,
    /// Relative tolerance on reduced costs, as a fraction of `max|C|`.
    /// An arc enters the basis only if its reduced cost is below `−tol · max|C|`.
    pub rel_tol: f64,
}

impl Default for EmdOptions {
    fn default() -> Self {
        Self {
            max_pivots: 0,
            rel_tol: 1e-12,
        }
    }
}

/// Exact OT solution.
#[derive(Clone, Debug)]
pub struct EmdResult {
    /// Dense optimal plan `P` (n×m, row-major). Has at most `n + m − 1` non-zeros.
    pub plan: Vec<f64>,
    /// Optimal cost `⟨P, C⟩`.
    pub cost: f64,
    /// Dual potential on sources (length n).
    pub u: Vec<f64>,
    /// Dual potential on targets (length m).
    pub v: Vec<f64>,
    /// Number of pivots performed.
    pub pivots: usize,
}

const STATE_TREE: i8 = 0;
const STATE_LOWER: i8 = 1;
const DIR_UP: i8 = 1; // pred arc is (u → parent)
const DIR_DOWN: i8 = -1; // pred arc is (parent → u)
const NONE: usize = usize::MAX;

/// Solve exact OT between `a` (n) and `b` (m) for cost `C` (n×m).
///
/// `b` is rescaled to the mass of `a` if they differ within `MASS_TOL`;
/// larger mismatches are an error (use the unbalanced module instead).
pub fn emd(a: &[f64], b: &[f64], cost: &[f64], opts: &EmdOptions) -> Result<EmdResult, OtError> {
    let n = a.len();
    let m = b.len();
    let sa = check_weights(a, "a")?;
    let sb = check_weights(b, "b")?;
    check_balanced(sa, sb)?;
    check_cost(cost, n, m)?;
    let scale = sa / sb;
    let b_scaled: Vec<f64> = b.iter().map(|&x| x * scale).collect();
    let mut ns = NetworkSimplex::new(n, m, cost, a, &b_scaled, opts);
    ns.run()?;
    ns.run_exact()?;
    Ok(ns.extract(cost))
}

/// Exact optimal matching with the diagonal as one extra node on each side
/// (persistence-diagram transport): `cost` is `(n+1)×(m+1)`, rows `0..n` and
/// columns `0..m` are points with unit mass, row `n` is a diagonal source of
/// supply `m`, column `m` a diagonal sink of demand `n`, and `C[n][m] = 0`.
///
/// The simplex starts from the feasible basis that sends every point to the
/// other side's diagonal (instead of the artificial star), and arcs with
/// `C_ij ≥ C_im + C_nj` are never priced: rerouting such a pair through the
/// two diagonals costs no more and is always feasible (the diagonal–diagonal
/// arc carries one unit per matched pair), so some optimum avoids them.
pub(crate) fn diagonal_matching(n: usize, m: usize, cost: &[f64]) -> Result<EmdResult, OtError> {
    let (rows, cols) = (n + 1, m + 1);
    let mut a = vec![1.0; rows];
    a[n] = m as f64;
    let mut b = vec![1.0; cols];
    b[m] = n as f64;
    let opts = EmdOptions::default();
    let mut ns = NetworkSimplex::new(rows, cols, cost, &a, &b, &opts);
    ns.init_diagonal();
    // The pricing tolerance follows the largest cost that is ever priced
    // (diagonal arcs and the pairs kept below), not the largest cost: a
    // pruned far pair costs up to distance^q (10^18 for 10^6 apart at q = 3)
    // and would otherwise make the tolerance large enough that no improving
    // arc enters.
    let mut cmax = 0.0_f64;
    for i in 0..n {
        cmax = cmax.max(cost[i * cols + m].abs());
    }
    for j in 0..m {
        cmax = cmax.max(cost[n * cols + j].abs());
    }
    for i in 0..n {
        let ci = cost[i * cols + m];
        for j in 0..m {
            let c = cost[i * cols + j];
            if c >= ci + cost[n * cols + j] {
                ns.price[i * cols + j] = f64::INFINITY;
            } else {
                cmax = cmax.max(c.abs());
            }
        }
    }
    ns.tol = opts.rel_tol * cmax.max(1e-300);
    ns.run()?;
    ns.run_exact()?;
    Ok(ns.extract(cost))
}

/// Network simplex on the complete bipartite transportation graph.
///
/// Nodes: sources `0..n`, targets `n..n+m`, artificial root `n+m`.
/// Arcs: real arcs `e = i*m + j` for `(i → j)`, then `n+m` artificial arcs
/// connecting every node with the root.
struct NetworkSimplex<'a> {
    n: usize,
    m: usize,
    node_num: usize,
    arc_num: usize, // real arcs
    root: usize,
    cost: &'a [f64],
    art_cost: f64,
    tol: f64,
    max_pivots: usize,

    // per-arc (real + artificial): flow and state; costs of real arcs come from `cost`.
    flow: Vec<f64>,
    state: Vec<i8>,
    art_arc_cost: Vec<f64>, // cost of artificial arc for node u (index u)
    /// Pricing copy of the real arc costs: `C_e` for arcs at their lower
    /// bound, `+∞` for tree arcs (so pricing never reads `state`).
    price: Vec<f64>,

    // per-node spanning-tree structure
    pi: Vec<f64>,
    parent: Vec<usize>,
    pred: Vec<usize>, // arc to parent
    pred_dir: Vec<i8>,
    thread: Vec<usize>,
    rev_thread: Vec<usize>,
    succ_num: Vec<usize>,
    last_succ: Vec<usize>,
    dirty_revs: Vec<usize>,

    // pivot state
    block_size: usize,
    next_arc: usize,
    in_arc: usize,
    join: usize,
    u_in: usize,
    v_in: usize,
    u_out: usize,
    delta: f64,
    pivots: usize,
}

impl<'a> NetworkSimplex<'a> {
    fn new(n: usize, m: usize, cost: &'a [f64], a: &[f64], b: &[f64], opts: &EmdOptions) -> Self {
        let node_num = n + m;
        let arc_num = n * m;
        let root = node_num;
        let all_arcs = arc_num + node_num;
        let cmax = cost.iter().fold(0.0_f64, |mx, &c| mx.max(c.abs()));
        // Artificial arcs must never be attractive: cost larger than any path.
        let art_cost = (cmax + 1.0) * (node_num as f64 + 1.0);
        let tol = opts.rel_tol * cmax.max(1e-300);
        let max_pivots = if opts.max_pivots == 0 {
            100usize
                .saturating_mul(node_num)
                .saturating_mul(n.max(m))
                .max(1000)
        } else {
            opts.max_pivots
        };
        let block_size = ((arc_num as f64).sqrt() as usize).max(10);

        let mut s = Self {
            n,
            m,
            node_num,
            arc_num,
            root,
            cost,
            art_cost,
            tol,
            max_pivots,
            flow: vec![0.0; all_arcs],
            state: vec![STATE_LOWER; all_arcs],
            art_arc_cost: vec![0.0; node_num],
            price: cost.to_vec(),
            pi: vec![0.0; node_num + 1],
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
            in_arc: NONE,
            join: NONE,
            u_in: NONE,
            v_in: NONE,
            u_out: NONE,
            delta: 0.0,
            pivots: 0,
        };
        s.init(a, b);
        s
    }

    /// Initial basis: a star of artificial arcs at the root. Sources (supply
    /// ≥ 0) get arc `u → root` at cost 0 carrying `a_u`; targets get
    /// `root → u` at cost `art_cost` carrying `b_u`.
    fn init(&mut self, a: &[f64], b: &[f64]) {
        let root = self.root;
        self.parent[root] = NONE;
        self.pred[root] = NONE;
        self.thread[root] = 0;
        self.rev_thread[0] = root;
        self.succ_num[root] = self.node_num + 1;
        self.last_succ[root] = self.node_num - 1;
        self.pi[root] = 0.0;
        for u in 0..self.node_num {
            let e = self.arc_num + u;
            self.parent[u] = root;
            self.pred[u] = e;
            self.thread[u] = u + 1;
            self.rev_thread[u + 1] = u;
            self.succ_num[u] = 1;
            self.last_succ[u] = u;
            self.state[e] = STATE_TREE;
            if u < self.n {
                // supply node: arc u → root
                self.pred_dir[u] = DIR_UP;
                self.pi[u] = 0.0;
                self.flow[e] = a[u];
                self.art_arc_cost[u] = 0.0;
            } else {
                // demand node: arc root → u
                self.pred_dir[u] = DIR_DOWN;
                self.pi[u] = self.art_cost;
                self.flow[e] = b[u - self.n];
                self.art_arc_cost[u] = self.art_cost;
            }
        }
    }

    /// Basis for [`diagonal_matching`]: source points hang off the target
    /// diagonal (flow 1), target points off the source diagonal (flow 1), the
    /// two diagonals are joined by their zero-flow arc, and the root by the
    /// source diagonal's artificial arc. Preorder: root, source diagonal,
    /// target diagonal, source points, target points.
    fn init_diagonal(&mut self) {
        let (rows, cols, root) = (self.n, self.m, self.root);
        let (dx, dy) = (rows - 1, rows + cols - 1);
        for u in 0..self.node_num {
            let e = self.arc_num + u;
            self.state[e] = STATE_LOWER;
            self.flow[e] = 0.0;
        }
        let tree_arc = |s: &mut Self, u: usize, par: usize, e: usize, dir: i8, flow: f64| {
            s.parent[u] = par;
            s.pred[u] = e;
            s.pred_dir[u] = dir;
            s.state[e] = STATE_TREE;
            s.flow[e] = flow;
            if e < s.arc_num {
                s.price[e] = f64::INFINITY;
            }
            // reduced cost 0 on the tree arc: C + π_source − π_target = 0
            s.pi[u] = s.pi[par] - (dir as f64) * s.arc_cost(e);
            s.succ_num[u] = 1;
            s.last_succ[u] = u;
        };
        self.parent[root] = NONE;
        self.pred[root] = NONE;
        self.pi[root] = 0.0;
        tree_arc(self, dx, root, self.arc_num + dx, DIR_UP, 0.0);
        tree_arc(self, dy, dx, dx * cols + cols - 1, DIR_DOWN, 0.0);
        for i in 0..rows - 1 {
            tree_arc(self, i, dy, i * cols + cols - 1, DIR_UP, 1.0);
        }
        for j in 0..cols - 1 {
            tree_arc(self, rows + j, dx, dx * cols + j, DIR_DOWN, 1.0);
        }
        let order: Vec<usize> = [root, dx, dy]
            .into_iter()
            .chain(0..rows - 1)
            .chain(rows..rows + cols - 1)
            .collect();
        for k in 0..order.len() {
            let (u, v) = (order[k], order[(k + 1) % order.len()]);
            self.thread[u] = v;
            self.rev_thread[v] = u;
        }
        self.succ_num[root] = self.node_num + 1;
        self.succ_num[dx] = self.node_num;
        self.succ_num[dy] = rows;
        let last = *order.last().unwrap();
        self.last_succ[root] = last;
        self.last_succ[dx] = last;
        self.last_succ[dy] = if rows > 1 { rows - 2 } else { dy };
    }

    #[inline]
    fn arc_cost(&self, e: usize) -> f64 {
        if e < self.arc_num {
            self.cost[e]
        } else {
            self.art_arc_cost[e - self.arc_num]
        }
    }

    #[inline]
    fn arc_source(&self, e: usize) -> usize {
        if e < self.arc_num {
            e / self.m
        } else {
            let u = e - self.arc_num;
            if u < self.n {
                u
            } else {
                self.root
            }
        }
    }

    #[inline]
    fn arc_target(&self, e: usize) -> usize {
        if e < self.arc_num {
            self.n + e % self.m
        } else {
            let u = e - self.arc_num;
            if u < self.n {
                self.root
            } else {
                u
            }
        }
    }

    /// Block search pivot over the real arcs only (artificial arcs never
    /// re-enter: they are at their lower bound with hugely positive reduced
    /// cost once they leave). Picks the first arc, in scan order from
    /// `next_arc`, attaining the most negative reduced cost of the first
    /// block that contains one below `−tol`.
    fn find_entering_arc(&mut self) -> bool {
        let m = self.m;
        let n = self.n;
        let total = self.arc_num;
        let mut min = -self.tol;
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

    fn find_join_node(&mut self) {
        let mut u = self.arc_source(self.in_arc);
        let mut v = self.arc_target(self.in_arc);
        while u != v {
            if self.succ_num[u] < self.succ_num[v] {
                u = self.parent[u];
            } else {
                v = self.parent[v];
            }
        }
        self.join = u;
    }

    /// Find the leaving arc on the cycle formed by the entering arc. With
    /// uncapacitated arcs the entering arc can never be the bottleneck.
    /// Flow is pushed `source → target` along the entering arc, then from
    /// `target` up to `join` and from `join` down to `source`.
    fn find_leaving_arc(&mut self) -> bool {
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
        result != 0
    }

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

    /// The entering arc joins the tree, the leaving arc drops to its lower bound.
    fn exchange_arcs(&mut self) {
        self.state[self.in_arc] = STATE_TREE;
        self.price[self.in_arc] = f64::INFINITY;
        let e_out = self.pred[self.u_out];
        self.flow[e_out] = 0.0; // clear rounding residue on the leaving arc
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
    /// reduced cost: for arc `s → t`, `C + π_s − π_t = 0`.
    fn update_potential(&mut self) {
        let u_in = self.u_in;
        let v_in = self.v_in;
        let sigma = self.pi[v_in]
            - self.pi[u_in]
            - (self.pred_dir[u_in] as f64) * self.arc_cost(self.in_arc);
        let end = self.thread[self.last_succ[u_in]];
        let mut u = u_in;
        while u != end {
            self.pi[u] += sigma;
            u = self.thread[u];
        }
    }

    /// One pivot on `self.in_arc`.
    fn pivot(&mut self) -> Result<(), OtError> {
        if self.pivots >= self.max_pivots {
            return Err(OtError::IterationLimit);
        }
        self.pivots += 1;
        self.find_join_node();
        let change = self.find_leaving_arc();
        self.change_flow();
        if change {
            self.exchange_arcs();
            self.update_tree_structure();
            self.update_potential();
        }
        #[cfg(test)]
        self.check_invariants();
        Ok(())
    }

    /// Recompute every potential from the tree, down the thread (a preorder,
    /// so a parent comes before its children): `π_u = π_parent − dir_u ·
    /// C(pred_u)`. This drops the rounding the incremental updates
    /// accumulated. Potentials are defined up to a constant; the root is set
    /// so its first child sits at 0. After the main phase the root keeps one
    /// artificial arc of cost up to `art_cost ≈ (max C + 1)(n + m + 1)`, and
    /// with the root at 0 that cost would sit in every real potential and
    /// swamp small reduced costs.
    fn recompute_potentials(&mut self) {
        let root = self.root;
        let first = self.thread[root];
        self.pi[root] = (self.pred_dir[first] as f64) * self.arc_cost(self.pred[first]);
        let mut u = first;
        while u != root {
            let par = self.parent[u];
            self.pi[u] = self.pi[par] - (self.pred_dir[u] as f64) * self.arc_cost(self.pred[u]);
            u = self.thread[u];
        }
    }

    /// Exact pricing after [`Self::run`] has converged: with potentials
    /// recomputed from the tree before every search, pivot on an arc whose
    /// reduced cost is negative beyond the rounding of computing it
    /// ([`segment_min_exact`]), however small it is next to the largest
    /// cost, until none is left. `run`'s tolerance `rel_tol · max C` is what
    /// keeps the main phase from chasing rounding noise; this phase takes the
    /// improvements it leaves (with costs that are q-th powers they span many
    /// orders of magnitude). At most `4 (n + m)` pivots: the phase then
    /// stops and keeps the plan, which `run` already certified to its
    /// tolerance.
    fn run_exact(&mut self) -> Result<(), OtError> {
        for _ in 0..4 * self.node_num {
            self.recompute_potentials();
            if !self.find_entering_arc_exact() {
                break;
            }
            self.pivot()?;
        }
        Ok(())
    }

    /// Block search like [`Self::find_entering_arc`] over the arcs that
    /// [`segment_min_exact`] lets through: the first block holding one, its
    /// most negative reduced cost.
    fn find_entering_arc_exact(&mut self) -> bool {
        let (n, m, total) = (self.n, self.m, self.arc_num);
        let mut best = f64::INFINITY;
        let mut found = NONE;
        let mut cnt = self.block_size;
        let mut e = self.next_arc;
        let mut scanned = 0;
        while scanned < total {
            let i = e / m;
            let j0 = e - i * m;
            let len = (m - j0).min(cnt).min(total - scanned);
            let pi_i = self.pi[i];
            let price = &self.price[e..e + len];
            let pit = &self.pi[n + j0..n + j0 + len];
            let seg = segment_min_exact(price, pi_i, pit);
            if seg < best {
                let k = price
                    .iter()
                    .zip(pit)
                    .position(|(&c, &p)| exact_rc(c, pi_i, p) == seg)
                    .unwrap_or(0);
                found = e + k;
                best = seg;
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

    fn run(&mut self) -> Result<(), OtError> {
        while self.find_entering_arc() {
            self.pivot()?;
        }
        // Any positive flow left on an artificial arc means infeasibility
        // (cannot happen for balanced input, but check rather than trust).
        let tol = self.tol.max(1e-12);
        for u in 0..self.node_num {
            if self.flow[self.arc_num + u] > tol * (self.node_num as f64) {
                return Err(OtError::Infeasible);
            }
        }
        Ok(())
    }

    /// Debug-only structural check of the spanning-tree bookkeeping.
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
                if e < self.arc_num {
                    assert_eq!(self.price[e], f64::INFINITY, "tree arc {e} priced");
                }
                let rc = self.arc_cost(e) + self.pi[s] - self.pi[t];
                assert!(
                    rc.abs() <= 1e-9 * self.art_cost,
                    "tree arc reduced cost {rc} at {v}"
                );
            }
        }
    }

    fn extract(&self, cost: &[f64]) -> EmdResult {
        let (n, m) = (self.n, self.m);
        let mut plan = vec![0.0; n * m];
        let mut total = 0.0;
        for e in 0..self.arc_num {
            let f = self.flow[e];
            if f > 0.0 {
                plan[e] = f;
                total += f * cost[e];
            }
        }
        // Duals: reduced cost C_ij + π_i − π_j ≥ 0 ⇒ u_i = −π_i, v_j = π_j.
        let u: Vec<f64> = (0..n).map(|i| -self.pi[i]).collect();
        let v: Vec<f64> = (0..m).map(|j| self.pi[n + j]).collect();
        // Normalise so that Σ_i u_i = 0 is not imposed (POT doesn't either); but
        // shift so u_0 = 0? Keep raw: duals are defined up to a constant.
        EmdResult {
            plan,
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

/// The reduced cost `c + π_i − π_j` if it is negative beyond the rounding of
/// computing it (two operations, `|err| ≤ ε (|c| + |π_i| + |π_j|)`, doubled),
/// else `+∞`. Tree and pruned arcs have `c = +∞` and never qualify.
#[inline]
fn exact_rc(c: f64, pi_i: f64, pj: f64) -> f64 {
    let v = c + pi_i - pj;
    let thr = 2.0 * f64::EPSILON * (c.abs() + pi_i.abs() + pj.abs());
    if v < -thr {
        v
    } else {
        f64::INFINITY
    }
}

/// `min_k exact_rc(price_k, pi_i, pit_k)` over a row segment, four lanes,
/// branch-free like [`segment_min`].
#[inline]
fn segment_min_exact(price: &[f64], pi_i: f64, pit: &[f64]) -> f64 {
    let pit = &pit[..price.len()];
    let mut mn = [f64::INFINITY; 4];
    let mut cc = price.chunks_exact(4);
    let mut pc = pit.chunks_exact(4);
    for (c, p) in (&mut cc).zip(&mut pc) {
        for l in 0..4 {
            let v = exact_rc(c[l], pi_i, p[l]);
            mn[l] = if v < mn[l] { v } else { mn[l] };
        }
    }
    let lo = if mn[1] < mn[0] { mn[1] } else { mn[0] };
    let hi = if mn[3] < mn[2] { mn[3] } else { mn[2] };
    let mut out = if hi < lo { hi } else { lo };
    for (&c, &p) in cc.remainder().iter().zip(pc.remainder()) {
        let v = exact_rc(c, pi_i, p);
        if v < out {
            out = v;
        }
    }
    out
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
    let two_sum = |x: f64, y: f64| {
        let s = x + y;
        let t = s - x;
        (s, (x - (s - t)) + (y - t))
    };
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
        let a = [0.25; 4];
        let c: Vec<f64> = (0..16).map(|e| ((e * 7) % 11) as f64).collect();
        // Enough pivots: succeeds and reports the count.
        let r = emd(
            &a,
            &a,
            &c,
            &EmdOptions {
                max_pivots: 1000,
                rel_tol: 1e-12,
            },
        )
        .unwrap();
        certify(&a, &a, &c, &r, 1e-12);
        assert!(r.pivots > 0 && r.pivots <= 1000);
        // Too few: IterationLimit.
        let e = emd(
            &a,
            &a,
            &c,
            &EmdOptions {
                max_pivots: 1,
                rel_tol: 1e-12,
            },
        )
        .unwrap_err();
        assert_eq!(e, OtError::IterationLimit);
    }

    #[test]
    fn infeasible_supplies_are_reported() {
        // Bypass the public rescaling: total supply ≠ total demand leaves flow on
        // an artificial arc, which the solver must report rather than hide.
        let a = [0.6, 0.6];
        let b = [0.5, 0.5];
        let c = [1.0, 2.0, 2.0, 1.0];
        let mut ns = NetworkSimplex::new(2, 2, &c, &a, &b, &EmdOptions::default());
        assert_eq!(ns.run().unwrap_err(), OtError::Infeasible);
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
    fn exact_pricing_takes_any_negative_beyond_rounding() {
        // reduced cost c + π_i − π_j; only values below −2ε(|c| + |π_i| + |π_j|) count
        assert_eq!(exact_rc(1.0, 0.0, 1.0 + 1e-12), 1.0 - (1.0 + 1e-12));
        assert_eq!(exact_rc(1.0, 0.0, 1.0 + 1e-17), f64::INFINITY);
        assert_eq!(exact_rc(f64::INFINITY, 0.0, 5.0), f64::INFINITY);
        // the best qualifying arc, in the four lanes and in the remainder
        let pit = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for k in 0..7 {
            let mut price = [1.0; 7];
            price[k] = -1e-9;
            assert_eq!(segment_min_exact(&price, 0.0, &pit), -1e-9, "lane {k}");
        }
        assert_eq!(segment_min_exact(&[1.0; 7], 0.0, &pit), f64::INFINITY);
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
                let r = diagonal_matching(n, m, &c).unwrap();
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
