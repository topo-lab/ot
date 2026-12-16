//! Square problems whose masses are all equal: linear assignment.
//!
//! **Search.** Shortest augmenting paths in the form of Jonker & Volgenant
//! (1987, *A shortest augmenting path algorithm for dense and sparse linear
//! assignment problems*, Computing 38:325–340), written from the paper's
//! description. Column prices `v_j` define reduced costs `C_ij − v_j`, and an
//! assigned row always has its column at the least reduced cost of its row.
//!
//! 1. *Column reduction*: `v_j` is the least cost of column `j`, and each
//!    column goes to the row attaining it if that row has none yet (columns
//!    taken from the last).
//! 2. *Augmentation*: from each row still free, Dijkstra over the columns with
//!    the reduced costs until a free column is the closest; the prices of the
//!    scanned columns drop by their distance below the path's, and the
//!    assignment flips along the path.
//!
//! The paper's other two initialisation steps are left out, measured on
//! squared distances between random points (the size sweep's inputs):
//! reduction transfer changed the number of Dijkstra relaxations by about 1 %
//! for a pass over the assigned rows, and augmenting row reduction (auction
//! steps from the free rows) took 9n steps at n = 16 to 128, the cap it was
//! given, and left the searches about as long.
//!
//! Every step compares and subtracts costs and prices; the prices are rounded
//! and only guide the search. The assignment it ends with is returned only
//! with an exact certificate of optimality ([`Work::certify`]); otherwise the
//! caller runs the network simplex. No tolerance has the dimension of a cost.

use super::{down, two_sum, EmdSparse, NONE};

/// `2⁻⁵³`, the unit roundoff of `f64`.
const EPS: f64 = 1.0 / (1u64 << 53) as f64;
/// `16ε`, the screen's bound relative to a magnitude (see [`Work::certify`]).
const K: f64 = 16.0 * EPS;
/// `2⁻¹⁰⁷²`, four units of the subnormal grid (see [`Work::certify`]).
const TINY: f64 = f64::from_bits(4);
/// `2¹⁰²⁰`: the certificate takes costs and potentials below it in
/// magnitude, so no sum it forms (at most four such terms) overflows.
const LIMIT: f64 = f64::from_bits((1023 + 1020) << 52);
/// `2⁻³⁰`: the largest drop of a row potential, relative to the row's
/// largest cost plus its potential, that [`Work::lower`] applies.
const SHIFT_MAX: f64 = 1.0 / (1u64 << 30) as f64;

/// What [`Work::solve`] found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Outcome {
    /// The optimal assignment, certified, is in the output.
    Solved,
    /// Not certified: the caller runs the simplex.
    Declined,
    /// A cost is NaN or infinite.
    NonFinite,
    /// A certified result cannot be expressed in the original units.
    OutOfRange,
}

/// Buffers of the search and the certificate, kept between solves so that
/// repeated solves of the same size allocate nothing.
#[derive(Clone, Debug, Default)]
pub(crate) struct Work {
    /// The `n` the buffers below have the length of ([`Work::prepare`]).
    size: usize,
    /// Number of rows free after column reduction, of columns still free.
    nf: usize,
    nc: usize,
    /// Column of each row (`NONE`: free).
    x: Vec<usize>,
    /// Row of each column (`NONE`: free).
    y: Vec<usize>,
    /// Column prices `v_j` of the search.
    v: Vec<f64>,
    /// Distances of the columns in a search; `+∞` once scanned, when the
    /// column's price is set to `−∞` for the rest of the search, so that it
    /// is neither relaxed (every new distance is `+∞` or NaN) nor chosen.
    d: Vec<f64>,
    /// Search tree: the row each column was reached from (64 bits, to move
    /// in the lanes of `d`); in column reduction, the row of each column's
    /// minimum.
    pred: Vec<u64>,
    /// Columns still free (the first `nc`).
    free_cols: Vec<usize>,
    /// Columns scanned by a search, with their distances and prices.
    scanned: Vec<(usize, f64, f64)>,
    /// Rows free after column reduction (the first `nf`).
    free: Vec<usize>,
    /// Per column, the row of the last arc into it that the search left
    /// tight (`NONE`: none besides its pair): its predecessor in the last
    /// search tree that scanned it, the row that left it on an augmenting
    /// path, or, for a column free after column reduction, the row of its
    /// minimum (which kept another column).
    tight: Vec<usize>,
    /// `M_i = max_j |C_ij|` per row (finite costs, magnitudes below
    /// [`LIMIT`], integer costs below `2⁵¹`, the scale of a row's drop).
    row_max: Vec<f64>,
    /// Row potentials `u_i` of the certificate.
    u: Vec<f64>,
    /// The screen's bound `b_i = 16ε |u_i| + 2⁻¹⁰⁷²` per row (from the
    /// current `u_i`), 0 with integer costs.
    b: Vec<f64>,
    /// Column potentials of the certificate, `v'_j = C_{y_j j} − u_{y_j} =
    /// hi_j + lo_j` exactly (an error-free sum).
    hi: Vec<f64>,
    lo: Vec<f64>,
    /// `hi_j + (16ε |hi_j| + 2 |lo_j|)`, rounded: the column's term of the screen.
    q: Vec<f64>,
    /// [`Work::heights`]: each row's parent (the row of the tight arc into its
    /// column), number of children still unsettled, and drop.
    parent: Vec<usize>,
    children: Vec<usize>,
    delta: Vec<f64>,
    /// Per column: queued to be screened again.
    flag: Vec<bool>,
    /// Columns whose potential rose.
    queue: Vec<usize>,
}

impl Work {
    /// Empty buffers.
    pub(crate) const fn new() -> Self {
        Self {
            size: 0,
            nf: 0,
            nc: 0,
            x: Vec::new(),
            y: Vec::new(),
            v: Vec::new(),
            d: Vec::new(),
            pred: Vec::new(),
            free_cols: Vec::new(),
            scanned: Vec::new(),
            free: Vec::new(),
            tight: Vec::new(),
            row_max: Vec::new(),
            u: Vec::new(),
            b: Vec::new(),
            hi: Vec::new(),
            lo: Vec::new(),
            q: Vec::new(),
            parent: Vec::new(),
            children: Vec::new(),
            delta: Vec::new(),
            flag: Vec::new(),
            queue: Vec::new(),
        }
    }

    /// The optimal assignment for the `n × n` costs `c` (row-major), each
    /// pair carrying mass `w`, written to `out` when it is certified (`out`
    /// is unspecified otherwise).
    #[cfg(test)]
    pub(crate) fn solve(&mut self, n: usize, c: &[f64], w: f64, out: &mut EmdSparse) -> Outcome {
        self.solve_with::<false>(n, c, w, 0, out)
    }

    /// The scalar kernels can also be selected at compile time as a test oracle.
    pub(super) fn solve_with<const SCALAR: bool>(
        &mut self,
        n: usize,
        c: &[f64],
        w: f64,
        shift: i32,
        out: &mut EmdSparse,
    ) -> Outcome {
        self.prepare(n);
        if !self.reduce_columns::<SCALAR>(n, c) {
            return Outcome::NonFinite;
        }
        let mut ok = true;
        for t in 0..self.nf {
            ok = ok && self.path::<SCALAR>(n, c, self.free[t]);
        }
        if !(ok && self.certify(n, c)) {
            return Outcome::Declined;
        }
        out.support.clear();
        out.support
            .extend(self.x.iter().enumerate().map(|(i, &j)| i * n + j));
        out.mass.clear();
        memory_phase::capacity_resize!(out.mass, n, (n) as u64, w);
        out.u.clear();
        out.u.extend_from_slice(&self.u);
        out.v.clear();
        out.v.extend_from_slice(&self.hi);
        out.pivots = 0;
        if super::scale::finish(out, c, shift).is_err() {
            return Outcome::OutOfRange;
        }
        Outcome::Solved
    }

    /// Every buffer at the length of an `n × n` problem (kept while `n`
    /// repeats); each step sets what it reads.
    fn prepare(&mut self, n: usize) {
        if self.size == n {
            return;
        }
        self.size = n;
        fit(&mut self.x, n, NONE);
        fit(&mut self.y, n, NONE);
        fit(&mut self.v, n, 0.0);
        fit(&mut self.d, n, 0.0);
        fit(&mut self.pred, n, 0);
        fit(&mut self.free_cols, n, NONE);
        fit(&mut self.scanned, n, (0, 0.0, 0.0));
        fit(&mut self.free, n, NONE);
        fit(&mut self.tight, n, NONE);
        fit(&mut self.row_max, n, 0.0);
        fit(&mut self.u, n, 0.0);
        fit(&mut self.b, n, 0.0);
        fit(&mut self.hi, n, 0.0);
        fit(&mut self.lo, n, 0.0);
        fit(&mut self.q, n, 0.0);
        fit(&mut self.parent, n, NONE);
        fit(&mut self.children, n, 0);
        fit(&mut self.delta, n, 0.0);
    }

    /// Column reduction, the row maxima `M_i` and the arcs it leaves tight.
    /// `false` if a cost is not finite (seen in the row maxima, which
    /// propagate NaN).
    fn reduce_columns<const SCALAR: bool>(&mut self, n: usize, c: &[f64]) -> bool {
        let Self {
            nf,
            nc,
            x,
            y,
            v,
            pred: at,
            free_cols,
            free,
            tight,
            row_max,
            ..
        } = self;
        let (x, y, v, at) = (&mut x[..n], &mut y[..n], &mut v[..n], &mut at[..n]);
        let (free, free_cols) = (&mut free[..n], &mut free_cols[..n]);
        let (tight, row_max) = (&mut tight[..n], &mut row_max[..n]);
        v.fill(f64::INFINITY);
        let mut finite = true;
        for (i, (row, mx)) in c.chunks_exact(n).zip(row_max.iter_mut()).enumerate() {
            *mx = kernels::reduce::<SCALAR>(row, v, at, i as u64);
            // NaN or +∞ exactly when a cost of the row is not finite
            finite &= *mx < f64::INFINITY;
        }
        if !finite {
            return false;
        }
        x.fill(NONE);
        for j in (0..n).rev() {
            // every cost is below the first price, +∞, so each column has
            // the row of its minimum
            let i = at[j] as usize;
            let take = x[i] == NONE;
            x[i] = if take { j } else { x[i] };
            y[j] = if take { i } else { NONE };
            tight[j] = if take { NONE } else { i };
        }
        // the free rows and columns, listed without branches
        let (mut r, mut s) = (0, 0);
        for k in 0..n {
            free[r] = k;
            r += usize::from(x[k] == NONE);
            free_cols[s] = k;
            s += usize::from(y[k] == NONE);
        }
        (*nf, *nc) = (r, s);
        true
    }

    /// Dijkstra from the free row `f` to the closest free column, then the
    /// flip along the path and the price update. `false` when no column is
    /// at a distance below `+∞` (prices that overflowed).
    fn path<const SCALAR: bool>(&mut self, n: usize, c: &[f64], f: usize) -> bool {
        let Self {
            nc,
            x,
            y,
            v,
            d,
            pred,
            free_cols,
            scanned,
            tight,
            ..
        } = self;
        let (x, y, v, d) = (&mut x[..n], &mut y[..n], &mut v[..n], &mut d[..n]);
        let (pred, tight, scanned) = (&mut pred[..n], &mut tight[..n], &mut scanned[..n]);
        let free_cols = &mut free_cols[..*nc];
        d.fill(f64::INFINITY);
        let (mut i, mut h, mut k) = (f, 0.0, 0);
        let (end, mu) = loop {
            let (mu, at, tie) =
                kernels::relax::<SCALAR>(&c[i * n..i * n + n], v, h, d, pred, i as u64);
            if at >= n {
                return false;
            }
            // a free column at the least distance ends the search (looked
            // for among ties only when two lanes tie at the minimum)
            let next = y[at];
            if next == NONE {
                break (at, mu);
            }
            if tie {
                if let Some(&j) = free_cols.iter().find(|&&j| d[j] == mu) {
                    break (j, mu);
                }
            }
            h = (c[next * n + at] - v[at]) - mu;
            // at most n − 1 columns are scanned: each is assigned
            scanned[k] = (at, mu, v[at]);
            k += 1;
            d[at] = f64::INFINITY;
            v[at] = f64::NEG_INFINITY;
            i = next;
        };
        for &(j, dj, vj) in scanned[..k].iter() {
            v[j] = vj + (dj - mu);
            tight[j] = pred[j] as usize;
        }
        let p = free_cols.iter().position(|&j| j == end).unwrap_or(0);
        free_cols[p] = free_cols[free_cols.len() - 1];
        *nc -= 1;
        let mut j = end;
        loop {
            let i = pred[j] as usize;
            y[j] = i;
            let next = x[i];
            x[i] = j;
            if i == f {
                break;
            }
            // the pair the row leaves stays tight
            tight[next] = i;
            j = next;
        }
        true
    }

    /// The certificate's starting duals: `u_i = C_{i x_i} − v_{x_i}` and the
    /// bounds `b_i`. `false` if a magnitude reaches [`LIMIT`].
    fn duals(&mut self, n: usize, c: &[f64]) -> bool {
        let Self {
            x,
            v,
            u,
            b,
            row_max,
            ..
        } = self;
        let mut ok = true;
        let rows = c.chunks_exact(n).zip(x.iter()).zip(row_max.iter());
        for (((row, &j), &mx), (ui, bi)) in rows.zip(u.iter_mut().zip(b.iter_mut())) {
            *ui = row[j] - v[j];
            ok &= ui.abs() < LIMIT && mx < LIMIT;
            *bi = bound(*ui);
        }
        ok
    }

    /// Exact certificate of optimality for the assignment `x`.
    ///
    /// **Duals.** Row potentials `u_i` (floats, see below) and, for every
    /// column, `v'_j = C_{y_j j} − u_{y_j}` held exactly as `hi_j + lo_j`
    /// (TwoSum). Then `u_i + v'_{x_i} = C_{i x_i}` exactly on every pair, and
    /// if every arc has `R_ij = C_ij − u_i − v'_j ≥ 0` (exactly), `(u, v')` is
    /// a feasible dual whose objective `Σ u_i + Σ v'_j` equals the
    /// assignment's cost, so the assignment is optimal (LP duality): any
    /// permutation `σ` costs `Σ_i C_{iσ(i)} ≥ Σ_i (u_i + v'_{σ(i)})`, the same
    /// sum. With masses `w`, the plan `w ·` permutation is an optimal
    /// transport plan, certified by `(w u, w v')`. Any float `u` will do for
    /// the argument; it starts as `C_{i x_i} − v_{x_i}` from the search's
    /// prices and is lowered ([`Work::heights`], [`Work::lower`]) so that the
    /// arcs the search left tight pass the screen.
    ///
    /// **Screen.** Every arc is screened in floating point:
    /// `t = (C_ij − u_i) − q_j ≥ b_i + 16ε |C_ij|` with `q_j = hi_j + (16ε
    /// |hi_j| + 2 |lo_j|)` and `b_i = 16ε |u_i| + 2⁻¹⁰⁷²` (`ε = 2⁻⁵³`, each
    /// operation rounded) implies `R_ij > 0`. Proof: with the standard model
    /// (`fl(a ± b) = (a ± b)(1 + δ)`, `|δ| ≤ ε`, exact when the result is
    /// subnormal; a product may also lose `η ≤ 2⁻¹⁰⁷⁵` to underflow), write
    /// `A = C_ij − u_i`, `a = fl(A)`, `P` the rounded `16ε |hi_j| + 2 |lo_j|`,
    /// `q = fl(hi_j + P)`. Then `A − hi_j = (a − q) + P − A δ₁ + (hi_j + P)
    /// δ₃`, so `R_ij = A − hi_j − lo_j ≥ (a − q) − ε |A| + (P (1 − ε) − ε
    /// |hi_j| − |lo_j|)`. The last term is at least `15ε |hi_j| + 0.9 |lo_j| −
    /// 2⁻¹⁰⁷⁵ ≥ −2⁻¹⁰⁷⁵`, and `a − q ≥ (1 − ε) t`. The rounded right side `T`
    /// is at least `(1 − ε)² 16ε (|C_ij| + |u_i|) + (1 − ε)² 6 · 2⁻¹⁰⁷⁵`
    /// (`16ε` times a float is exact but for underflow), and `ε |A|` is at
    /// most `ε (|C_ij| + |u_i|)`. So `R_ij ≥ (1 − ε) T − ε |A| − 2⁻¹⁰⁷⁵`,
    /// which is at least `14ε (|C_ij| + |u_i|) + 4 · 2⁻¹⁰⁷⁵ > 0`. The bound
    /// follows each arc's own magnitude: one far pair in a row does not
    /// loosen it for the others. Every magnitude stays below [`LIMIT`]
    /// (checked), so nothing overflows, and every `t` is finite. A row's own
    /// pair always fails the screen (`t ≤ 0`), so a row passes when no other
    /// arc fails (counted in lanes, it vectorises), and is otherwise read arc
    /// by arc.
    ///
    /// **Exact check.** An arc that fails the screen has the sign of `C_ij −
    /// u_i − C_{y_j j} + u_{y_j}` taken exactly ([`sign4`]). If it is negative,
    /// `u_i` drops to the largest float that makes the arc non-negative.
    /// That raises every reduced cost of row `i` and lowers those of column
    /// `x_i` by the same amount (`v'_{x_i}` rises), so column `x_i` is screened
    /// again, arc by arc. An assignment that is not optimal has no such
    /// duals: after `4n + 8` corrections the caller runs the simplex instead.
    fn certify(&mut self, n: usize, c: &[f64]) -> bool {
        let mut ok = self.duals(n, c);
        // mostly exact ties among the tight arcs and integer costs: the exact
        // bounds, and no drop (see `heights`)
        let exact = ok && self.heights(n, c) && self.integral(n, c);
        if ok && !exact {
            self.lower(n);
        }
        ok = ok && self.columns(n, c, exact);
        if ok && self.screened(n, c, exact) {
            return true;
        }
        if exact {
            // back to the rounding bounds before arcs are read one by one
            for i in 0..n {
                self.b[i] = bound(self.u[i]);
            }
            ok = self.columns(n, c, false);
        }
        // some row has another arc that fails the screen: arc by arc
        self.flag.clear();
        memory_phase::capacity_resize!(self.flag, n, (n) as u64, false);
        self.queue.clear();
        let mut budget = 4 * n + 8;
        for i in 0..n {
            let (row, xi) = (&c[i * n..(i + 1) * n], self.x[i]);
            if !ok || count_failing(row, &self.q, self.u[i], self.b[i], K) <= 1 {
                continue;
            }
            for j in 0..n {
                let fails = !((row[j] - self.u[i]) - self.q[j] >= self.b[i] + K * row[j].abs());
                ok = ok && (j == xi || !fails || self.check(n, c, i, j, &mut budget));
            }
        }
        while let Some(j) = self.queue.pop().filter(|_| ok) {
            self.flag[j] = false;
            for i in 0..n {
                ok = ok && (i == self.y[j] || self.check(n, c, i, j, &mut budget));
            }
        }
        ok
    }

    /// Whether no row has an arc besides its own pair failing the screen
    /// (with the exact bounds of integer costs, none at all), from the total
    /// over all rows: each has at least one with the rounding bounds.
    fn screened(&self, n: usize, c: &[f64], exact: bool) -> bool {
        let k = if exact { 0.0 } else { K };
        let (mut lanes, mut tail) = ([0.0f64; 4], 0.0);
        for ((row, &ui), &bi) in c.chunks_exact(n).zip(&self.u).zip(&self.b) {
            let mut rc = row.chunks_exact(4);
            let mut qc = self.q[..n].chunks_exact(4);
            for (r, s) in (&mut rc).zip(&mut qc) {
                for l in 0..4 {
                    lanes[l] += if (r[l] - ui) - s[l] >= bi + k * r[l].abs() {
                        0.0
                    } else {
                        1.0
                    };
                }
            }
            for (&r, &s) in rc.remainder().iter().zip(qc.remainder()) {
                tail += if (r - ui) - s >= bi + k * r.abs() {
                    0.0
                } else {
                    1.0
                };
            }
        }
        (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + tail <= (n * usize::from(!exact)) as f64
    }

    /// Integer costs and row potentials below `2⁵¹` in magnitude: then every
    /// `C_ij − u_i`, `hi_j = C_{y_j j} − u_{y_j}` (`lo_j = 0`) and `(C_ij −
    /// u_i) − hi_j` is an integer below `2⁵³` and computed exactly, so the
    /// screen may ask `t ≥ 0` (`b_i = 0`, `q_j = hi_j`), and a row's own pair
    /// passes it (`t = 0`). Sets those bounds when it holds.
    fn integral(&mut self, n: usize, c: &[f64]) -> bool {
        let big = (1u64 << 51) as f64;
        let small = |x: &f64| x.abs() < big && *x == x.trunc();
        let ok =
            self.u.iter().all(small) && self.row_max.iter().all(|&r| r < big) && fraction(c) == 0.0;
        for b in self.b[..n].iter_mut().filter(|_| ok) {
            *b = 0.0;
        }
        ok
    }

    /// `hi_j`, `lo_j`, `q_j` of every column ([`Work::set_column`] for each;
    /// `q_j = hi_j` with exact integer arithmetic, see [`Work::integral`]).
    fn columns(&mut self, n: usize, c: &[f64], exact: bool) -> bool {
        let Self {
            y, u, hi, lo, q, ..
        } = self;
        let mut ok = true;
        let cols = y
            .iter()
            .zip(hi.iter_mut())
            .zip(lo.iter_mut().zip(q.iter_mut()));
        for (j, ((&i, hj), (lj, qj))) in cols.enumerate() {
            let (h, l) = two_sum(c[i * n + j], -u[i]);
            (*hj, *lj) = (h, l);
            *qj = if exact {
                h
            } else {
                h + (K * h.abs() + 2.0 * l.abs())
            };
            ok &= h.abs() < LIMIT;
        }
        ok
    }

    /// Drops for the row potentials that give the arcs the search left tight
    /// some room ([`Work::lower`] applies them). The tight arc `(i, j)` into
    /// row `k`'s column `j = x_k`, from row `i = tight[j]`, if still within
    /// its gap `g_k = 4 (b_i + b_k + 16ε (|C_ij| + |C_kj|))` of tight, makes
    /// `i` the parent of `k`: row `i` should drop at least `g_k` more than
    /// row `k` (whose drop raises `v'_j`). Every row has at most one parent,
    /// so the drops are heights in a forest, settled from the leaves up (rows
    /// on a cycle, if any, keep what their settled children give). Each such
    /// arc then gains about four times what the screen asks of it, while an
    /// arc with more room than the largest drop keeps its sign. A heuristic
    /// only: the certificate checks every arc whatever `u` is. Returns
    /// whether most of those arcs are ties in exact arithmetic (integer
    /// costs, say: then exact ties are many more than the recorded arcs, and
    /// dropping would take their room).
    fn heights(&mut self, n: usize, c: &[f64]) -> bool {
        let Self {
            x,
            tight,
            u,
            b,
            parent,
            children,
            delta,
            ..
        } = self;
        let (x, tight, u, b) = (&x[..n], &tight[..n], &u[..n], &b[..n]);
        let (parent, children, delta) = (&mut parent[..n], &mut children[..n], &mut delta[..n]);
        let gap = |i: usize, k: usize, j: usize| {
            4.0 * (b[i] + b[k] + K * (c[i * n + j].abs() + c[k * n + j].abs()))
        };
        children.fill(0);
        let (mut near, mut ties) = (0, 0);
        for (k, (&j, pk)) in x.iter().zip(parent.iter_mut()).enumerate() {
            let i = tight[j];
            *pk = NONE;
            if i == NONE || i == k {
                continue;
            }
            // still near tight (a later search may have moved it away)
            let (s, t) = (c[i * n + j] - u[i], c[k * n + j] - u[k]);
            let close = s - t < gap(i, k, j);
            *pk = if close { i } else { NONE };
            children[i] += usize::from(close);
            near += usize::from(close);
            // both differences exact and equal: a tie in exact arithmetic
            let exact =
                || two_sum(c[i * n + j], -u[i]).1 == 0.0 && two_sum(c[k * n + j], -u[k]).1 == 0.0;
            ties += usize::from(close && s == t && exact());
        }
        delta.fill(0.0);
        // from each leaf up while the parent has no unsettled child left; a
        // settled row's count becomes NONE, so it is not started from again
        for leaf in 0..n {
            let mut k = leaf;
            while children[k] == 0 {
                children[k] = NONE;
                let i = parent[k];
                if i == NONE {
                    break;
                }
                let through = delta[k] + gap(i, k, x[k]);
                delta[i] = if through > delta[i] {
                    through
                } else {
                    delta[i]
                };
                children[i] -= 1;
                k = i;
            }
        }
        2 * ties > near
    }

    /// Lowers each `u_i` by its drop from [`Work::heights`], unless some drop
    /// exceeds `2⁻³⁰ (M_i + |u_i|)` (costs of very different scales): the
    /// exact checks handle those problems.
    fn lower(&mut self, n: usize) {
        let Self {
            row_max,
            u,
            b,
            delta,
            ..
        } = self;
        let (row_max, u, b, delta) = (&row_max[..n], &mut u[..n], &mut b[..n], &delta[..n]);
        let mut fits = true;
        for i in 0..n {
            fits &= delta[i] <= SHIFT_MAX * (row_max[i] + u[i].abs());
        }
        if fits {
            for i in 0..n {
                u[i] -= delta[i];
                b[i] = bound(u[i]);
            }
        }
    }

    /// `hi_j`, `lo_j`, `q_j` of column `j` from the current `u` of its row;
    /// `false` if `|hi_j|` reaches [`LIMIT`].
    fn set_column(&mut self, n: usize, c: &[f64], j: usize) -> bool {
        let i = self.y[j];
        let (h, l) = two_sum(c[i * n + j], -self.u[i]);
        self.hi[j] = h;
        self.lo[j] = l;
        self.q[j] = h + (K * h.abs() + 2.0 * l.abs());
        h.abs() < LIMIT
    }

    /// Arc `(i, j)`: it passes the screen, or its exact reduced cost is
    /// non-negative, or a correction of `u_i` within the budget makes it so.
    /// `false` if none holds.
    fn check(&mut self, n: usize, c: &[f64], i: usize, j: usize, budget: &mut usize) -> bool {
        let k = self.y[j];
        let (cij, ckj, uk) = (c[i * n + j], c[k * n + j], self.u[k]);
        // R = C_ij − u_i − hi_j − lo_j; computed without rounding (integer
        // costs, say) when both differences are exact and lo_j is 0
        let (s1, e1) = two_sum(cij, -self.u[i]);
        let (s2, e2) = two_sum(s1, -self.hi[j]);
        let exact = e1 == 0.0 && e2 == 0.0 && self.lo[j] == 0.0;
        if (cij - self.u[i]) - self.q[j] >= self.b[i] + K * cij.abs()
            || (exact && s2 >= 0.0)
            || (!exact && sign4([cij, -self.u[i], -ckj, uk]) >= 0.0)
        {
            return true;
        }
        // the largest float u with C_ij − u − C_kj + u_k ≥ 0: from the sum
        // C_ij − C_kj + u_k rounded, down until the exact sign agrees
        let mut u = approx3([cij, -ckj, uk]);
        let mut tries = 0;
        while !(sign4([cij, -u, -ckj, uk]) >= 0.0) && tries < 4 {
            u = down(u);
            tries += 1;
        }
        let fixed = sign4([cij, -u, -ckj, uk]) >= 0.0 && u.abs() < LIMIT && *budget > 0;
        if !fixed {
            return false;
        }
        *budget -= 1;
        self.u[i] = u;
        self.b[i] = bound(u);
        let jx = self.x[i];
        if !self.flag[jx] {
            self.flag[jx] = true;
            self.queue.push(jx);
        }
        self.set_column(n, c, jx)
    }
}

/// `buf` at length `n` (new slots `x`); out of line, so that the many
/// buffers of [`Work::prepare`] share one copy of it per type.
#[inline(never)]
fn fit<T: Copy>(buf: &mut Vec<T>, n: usize, x: T) {
    memory_phase::capacity_resize!(buf, n, (n) as u64, x);
}

/// `b_i = 16ε |u_i| + 2⁻¹⁰⁷²`, the screen's bound for a row (an arc adds
/// `16ε |C_ij|`).
#[inline]
fn bound(u: f64) -> f64 {
    K * u.abs() + TINY
}

/// `Σ |x − trunc x|` in four lanes (vectorises): 0 exactly when every
/// entry is an integer (NaN or `+∞` otherwise for infinities).
fn fraction(x: &[f64]) -> f64 {
    let mut z = [0.0f64; 4];
    let mut ch = x.chunks_exact(4);
    for q in &mut ch {
        for l in 0..4 {
            z[l] += (q[l] - q[l].trunc()).abs();
        }
    }
    let tail = ch
        .remainder()
        .iter()
        .fold(0.0, |t, &v| t + (v - v.trunc()).abs());
    (z[0] + z[1]) + (z[2] + z[3]) + tail
}

/// How many `j` fail the screen `(row_j − u) − q_j ≥ b + k |row_j|` (NaN
/// fails), in four lanes (vectorises).
fn count_failing(row: &[f64], q: &[f64], u: f64, b: f64, k: f64) -> usize {
    let mut cnt = [0.0f64; 4];
    let mut rc = row.chunks_exact(4);
    let mut qc = q.chunks_exact(4);
    for (r, s) in (&mut rc).zip(&mut qc) {
        for l in 0..4 {
            cnt[l] += if (r[l] - u) - s[l] >= b + k * r[l].abs() {
                0.0
            } else {
                1.0
            };
        }
    }
    let mut total = (cnt[0] + cnt[1]) + (cnt[2] + cnt[3]);
    for (&r, &s) in rc.remainder().iter().zip(qc.remainder()) {
        total += if (r - u) - s >= b + k * r.abs() {
            0.0
        } else {
            1.0
        };
    }
    total as usize
}

/// Column reduction and relaxation use Wasm SIMD or AArch64 NEON where
/// available (the vectoriser leaves loops with two selected stores scalar).
/// The scalar fallback is also the test oracle. All backends make the same
/// operations on every element and pick the same column. A
/// relaxation keeps only the least distance in each lane and finds the
/// column afterwards, in a pass over the distances: with a column index
/// carried in lanes beside them, `emd` took 23 to 27 % longer at n = 16 to
/// 32 (wasm in Node 24).
mod kernels {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    mod neon;

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    use self::neon as platform;
    #[cfg(not(any(
        target_arch = "wasm32",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    use self::scalar as platform;
    #[cfg(target_arch = "wasm32")]
    use self::simd as platform;

    /// One row of column reduction: where `row_j < v_j`, `v_j ← row_j` and
    /// `at_j ← r`. Returns `max_j |row_j|`, NaN if a cost is NaN (as wasm's
    /// `f64x2.max`).
    #[inline]
    pub(super) fn reduce<const SCALAR: bool>(
        row: &[f64],
        v: &mut [f64],
        at: &mut [u64],
        r: u64,
    ) -> f64 {
        if SCALAR {
            scalar::reduce(row, v, at, r)
        } else {
            platform::reduce(row, v, at, r)
        }
    }

    /// One relaxation of Dijkstra through a row: where `(row_j − v_j) − h <
    /// d_j`, `d_j ←` that and `pred_j ← r`. Returns the least distance over
    /// the columns (a scanned one, at `+∞`, is never below another), the
    /// first column at it and its distance (`NONE` if none is below `+∞`),
    /// and whether two of four lanes (columns `j mod 4`, but for the last `n
    /// mod 4`) hold it. Same lanes as the wasm kernel.
    #[inline]
    pub(super) fn relax<const SCALAR: bool>(
        row: &[f64],
        v: &[f64],
        h: f64,
        d: &mut [f64],
        pred: &mut [u64],
        r: u64,
    ) -> (f64, usize, bool) {
        if SCALAR {
            scalar::relax(row, v, h, d, pred, r)
        } else {
            platform::relax(row, v, h, d, pred, r)
        }
    }

    /// The least of four lanes, and whether two of them hold it.
    #[inline(always)]
    fn merge(lanes: [f64; 4]) -> (f64, bool) {
        let mut bv = lanes[0];
        for &b in &lanes[1..] {
            if b < bv {
                bv = b;
            }
        }
        (bv, lanes.iter().filter(|&&b| b == bv).count() > 1)
    }

    mod scalar {
        pub(super) fn reduce(row: &[f64], v: &mut [f64], at: &mut [u64], r: u64) -> f64 {
            let mut mx = 0.0f64;
            for ((vj, aj), &c) in v.iter_mut().zip(at.iter_mut()).zip(row) {
                if c < *vj {
                    *vj = c;
                    *aj = r;
                }
                mx = if c.is_nan() || c.abs() > mx {
                    c.abs()
                } else {
                    mx
                };
            }
            mx
        }

        pub(super) fn relax(
            row: &[f64],
            v: &[f64],
            h: f64,
            d: &mut [f64],
            pred: &mut [u64],
            r: u64,
        ) -> (f64, usize, bool) {
            let n = row.len();
            let mut lanes = [f64::INFINITY; 4];
            let cols = row.iter().zip(v).zip(d.iter_mut().zip(pred.iter_mut()));
            for (j, ((&c, &vj), (dj, pj))) in cols.enumerate() {
                let nd = (c - vj) - h;
                if nd < *dj {
                    *dj = nd;
                    *pj = r;
                }
                if j < n - n % 4 && *dj < lanes[j % 4] {
                    lanes[j % 4] = *dj;
                }
            }
            let (bv, tie) = super::merge(lanes);
            let bv = d[n - n % 4..]
                .iter()
                .fold(bv, |b, &x| if x < b { x } else { b });
            if !(bv < f64::INFINITY) {
                return (bv, super::super::NONE, tie);
            }
            let at = d.iter().position(|&x| x == bv).unwrap_or(0);
            (d[at], at, tie)
        }
    }

    #[cfg(target_arch = "wasm32")]
    mod simd {
        use core::arch::wasm32::*;

        /// Two lanes from a slice of two (one `v128.load` once compiled).
        #[inline(always)]
        fn ld(s: &[f64]) -> v128 {
            f64x2(s[0], s[1])
        }

        /// Two lanes into a slice of two (one `v128.store`).
        #[inline(always)]
        fn st(s: &mut [f64], x: v128) {
            s[0] = f64x2_extract_lane::<0>(x);
            s[1] = f64x2_extract_lane::<1>(x);
        }

        /// As `ld`, `st` for 64-bit integers.
        #[inline(always)]
        fn ldu(s: &[u64]) -> v128 {
            u64x2(s[0], s[1])
        }

        #[inline(always)]
        fn stu(s: &mut [u64], x: v128) {
            s[0] = u64x2_extract_lane::<0>(x);
            s[1] = u64x2_extract_lane::<1>(x);
        }

        /// See `super::reduce`.
        pub(in super::super) fn reduce(row: &[f64], v: &mut [f64], at: &mut [u64], r: u64) -> f64 {
            let rr = u64x2_splat(r);
            let mut mx = f64x2_splat(0.0);
            let mut rc = row.chunks_exact(2);
            let mut vc = v.chunks_exact_mut(2);
            let mut ac = at.chunks_exact_mut(2);
            for ((cr, cv), ca) in (&mut rc).zip(&mut vc).zip(&mut ac) {
                let (c, vv) = (ld(cr), ld(cv));
                let less = f64x2_lt(c, vv);
                st(cv, v128_bitselect(c, vv, less));
                stu(ca, v128_bitselect(rr, ldu(ca), less));
                mx = f64x2_max(mx, f64x2_abs(c));
            }
            let (m0, m1) = (f64x2_extract_lane::<0>(mx), f64x2_extract_lane::<1>(mx));
            let mut m = if m1.is_nan() || m1 > m0 { m1 } else { m0 };
            let tail = rc.remainder().iter().zip(vc.into_remainder());
            for ((&c, vj), aj) in tail.zip(ac.into_remainder()) {
                if c < *vj {
                    *vj = c;
                    *aj = r;
                }
                m = if c.is_nan() || c.abs() > m {
                    c.abs()
                } else {
                    m
                };
            }
            m
        }

        /// See `super::relax`. Four columns a step in two pairs of
        /// lanes, each lane keeping its least distance (`f64x2.min`: no NaN
        /// reaches it, and the zero's sign is not looked at); the column is
        /// found afterwards, in a pass over the distances.
        pub(in super::super) fn relax(
            row: &[f64],
            v: &[f64],
            h: f64,
            d: &mut [f64],
            pred: &mut [u64],
            r: u64,
        ) -> (f64, usize, bool) {
            let n = row.len();
            let (v, d, pred) = (&v[..n], &mut d[..n], &mut pred[..n]);
            let (hh, rr) = (f64x2_splat(h), u64x2_splat(r));
            let (mut b0, mut b1) = (f64x2_splat(f64::INFINITY), f64x2_splat(f64::INFINITY));
            let mut rc = row.chunks_exact(4);
            let mut vc = v.chunks_exact(4);
            let mut dc = d.chunks_exact_mut(4);
            let mut pc = pred.chunks_exact_mut(4);
            for (((cr, cv), cd), cp) in (&mut rc).zip(&mut vc).zip(&mut dc).zip(&mut pc) {
                let (cd0, cd1) = cd.split_at_mut(2);
                let (cp0, cp1) = cp.split_at_mut(2);
                let nd0 = f64x2_sub(f64x2_sub(ld(&cr[..2]), ld(&cv[..2])), hh);
                let nd1 = f64x2_sub(f64x2_sub(ld(&cr[2..]), ld(&cv[2..])), hh);
                let (d0, d1) = (ld(cd0), ld(cd1));
                let (l0, l1) = (f64x2_lt(nd0, d0), f64x2_lt(nd1, d1));
                let (e0, e1) = (v128_bitselect(nd0, d0, l0), v128_bitselect(nd1, d1, l1));
                st(cd0, e0);
                st(cd1, e1);
                stu(cp0, v128_bitselect(rr, ldu(cp0), l0));
                stu(cp1, v128_bitselect(rr, ldu(cp1), l1));
                b0 = f64x2_min(b0, e0);
                b1 = f64x2_min(b1, e1);
            }
            let (bv, tie) = super::merge([
                f64x2_extract_lane::<0>(b0),
                f64x2_extract_lane::<1>(b0),
                f64x2_extract_lane::<0>(b1),
                f64x2_extract_lane::<1>(b1),
            ]);
            let mut bv = bv;
            let tail = rc.remainder().iter().zip(vc.remainder());
            let rest = dc.into_remainder().iter_mut().zip(pc.into_remainder());
            for ((&c, &vj), (dj, pj)) in tail.zip(rest) {
                let nd = (c - vj) - h;
                if nd < *dj {
                    *dj = nd;
                    *pj = r;
                }
                if *dj < bv {
                    bv = *dj;
                }
            }
            if !(bv < f64::INFINITY) {
                return (bv, super::super::NONE, tie);
            }
            // the first column at it, four at a time
            let bb = f64x2_splat(bv);
            let mut chunks = d.chunks_exact(4);
            let mut base = 0;
            for ch in &mut chunks {
                let e = v128_or(f64x2_eq(ld(&ch[..2]), bb), f64x2_eq(ld(&ch[2..]), bb));
                if v128_any_true(e) {
                    break;
                }
                base += 4;
            }
            let at = base + d[base..].iter().position(|&x| x == bv).unwrap_or(0);
            (d[at], at, tie)
        }
    }
}

/// The sum of `t` as a non-overlapping expansion, components in increasing
/// order of magnitude, zeros allowed (Shewchuk 1997, *Adaptive precision
/// floating-point arithmetic and fast robust geometric predicates*, Discrete
/// Comput. Geom. 18:305–363, Grow-Expansion applied term by term). Exact
/// while no partial sum overflows.
fn expansion<const K: usize>(t: [f64; K]) -> [f64; K] {
    let mut e = [0.0; K];
    for (len, &b) in t.iter().enumerate() {
        let mut q = b;
        for c in &mut e[..len] {
            let (s, err) = two_sum(q, *c);
            *c = err;
            q = s;
        }
        e[len] = q;
    }
    e
}

/// A number with the sign of the exact sum `t₀ + t₁ + t₂ + t₃` (0 when it
/// is 0): the largest non-zero component of its expansion, which exceeds
/// the sum of the others in magnitude.
#[inline(never)]
fn sign4(t: [f64; 4]) -> f64 {
    let e = expansion(t);
    e.iter()
        .rev()
        .fold(0.0, |s, &x| if s != 0.0 { s } else { x })
}

/// `t₀ + t₁ + t₂`, the expansion summed from its smallest component (within
/// a unit in the last place of the exact sum).
fn approx3(t: [f64; 3]) -> f64 {
    let e = expansion(t);
    (e[0] + e[1]) + e[2]
}

#[cfg(test)]
pub(super) fn assignment(n: usize, c: &[f64], w: f64) -> Option<EmdSparse> {
    let mut out = EmdSparse::default();
    (Work::new().solve(n, c, w, &mut out) == Outcome::Solved).then_some(out)
}

#[cfg(test)]
mod parity_tests;

#[cfg(test)]
mod tests {
    use super::super::{EmdOptions, EmdResult, NetworkSimplex};
    use super::*;

    pub(super) fn rng(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// The simplex's optimum of the same problem (uniform masses).
    fn simplex_cost(n: usize, c: &[f64]) -> f64 {
        let a = vec![1.0; n];
        let mut ns = NetworkSimplex::new(n, n, c, &EmdOptions::default());
        ns.init(&a, &a).unwrap();
        ns.solve().unwrap();
        ns.extract(0).unwrap().cost
    }

    #[test]
    fn integer_costs_take_the_exact_bounds() {
        // Integer costs tie everywhere: the screen asks t ≥ 0 (b_i = 0), every
        // pair passes it, and nothing is read arc by arc. Same optimum as the
        // simplex, and the LP certificate holds.
        for (n, k) in [(16, 2.0), (24, 6.0), (40, 1000.0), (64, 3.0)] {
            let mut next = rng(n as u64 * 977 + k as u64);
            let c: Vec<f64> = (0..n * n).map(|_| (next() * k).floor()).collect();
            let mut w = Work::new();
            let mut out = EmdSparse::default();
            assert_eq!(w.solve(n, &c, 1.0, &mut out), Outcome::Solved, "n={n}");
            assert!(w.b.iter().all(|&b| b == 0.0) && w.q == w.hi, "n={n}");
            assert_eq!(out.cost, simplex_cost(n, &c), "n={n}");
            let a = vec![1.0; n];
            let r = EmdResult::from(out);
            assert_eq!(super::super::tests::verify(&a, &a, &c, &r, 1e-12), Ok(()));
        }
    }

    #[test]
    fn a_wrong_assignment_is_never_certified() {
        // After the search, two rows trade columns: the assignment costs more
        // than the optimum, no duals certify it, and the corrections run out.
        for k in [0.0, 6.0] {
            for n in [5usize, 12, 33] {
                let mut next = rng(n as u64 + 7);
                let c: Vec<f64> = (0..n * n)
                    .map(|_| {
                        if k > 0.0 {
                            (next() * k).floor()
                        } else {
                            next()
                        }
                    })
                    .collect();
                let mut w = Work::new();
                w.prepare(n);
                assert!(w.reduce_columns::<false>(n, &c));
                for t in 0..w.nf {
                    assert!(w.path::<false>(n, &c, w.free[t]));
                }
                let before: f64 = (0..n).map(|i| c[i * n + w.x[i]]).sum();
                // the pair of rows whose trade costs the most
                let (mut p, mut q, mut worst) = (0, 1, f64::NEG_INFINITY);
                for i in 0..n {
                    for r in i + 1..n {
                        let (xi, xr) = (w.x[i], w.x[r]);
                        let more = c[i * n + xr] + c[r * n + xi] - c[i * n + xi] - c[r * n + xr];
                        if more > worst {
                            (p, q, worst) = (i, r, more);
                        }
                    }
                }
                assert!(worst > 0.0, "n={n}");
                let (xp, xq) = (w.x[p], w.x[q]);
                (w.x[p], w.x[q], w.y[xp], w.y[xq]) = (xq, xp, q, p);
                let after: f64 = (0..n).map(|i| c[i * n + w.x[i]]).sum();
                assert!(after > before);
                assert!(!w.certify(n, &c), "n={n} k={k}");
            }
        }
    }

    /// Costs whose magnitudes differ by many orders within a row: two
    /// clusters 10⁶ apart (squared distances), or uniform values scaled by
    /// 10^e with e from −9 to 9 per entry.
    fn mixed(n: usize, kind: usize, seed: u64) -> Vec<f64> {
        let mut next = rng(seed);
        if kind == 0 {
            let far = |i: usize, first: bool| if (i < n / 2) == first { 0.0 } else { 1e6 };
            let p: Vec<[f64; 4]> = (0..n).map(|_| [next(), next(), next(), next()]).collect();
            let sq = |a: f64, b: f64| (a - b) * (a - b);
            let cost = |i: usize, j: usize| {
                sq(p[i][0] + far(i, true), p[j][2] + far(j, false)) + sq(p[i][1], p[j][3])
            };
            (0..n * n).map(|e| cost(e / n, e % n)).collect()
        } else {
            (0..n * n)
                .map(|_| next() * 10f64.powi((next() * 19.0) as i32 - 9))
                .collect()
        }
    }

    #[test]
    fn mixed_magnitudes_are_certified_and_no_wrong_trade_is() {
        // The screen's bound follows each arc's own magnitude, so a far pair
        // does not leave the near ones to the exact checks: certified, and the
        // LP certificate holds (the simplex's own test-time check of its
        // potentials does not take costs from 1e-9 to 1e9). And every trade of
        // columns between two rows that costs more, by however little, is
        // refused.
        for kind in [0, 1] {
            for n in [6usize, 13, 20, 64] {
                let c = mixed(n, kind, n as u64 * 31 + kind as u64);
                let mut w = Work::new();
                let mut out = EmdSparse::default();
                assert_eq!(
                    w.solve(n, &c, 1.0, &mut out),
                    Outcome::Solved,
                    "n={n} kind={kind}"
                );
                if kind == 0 {
                    assert_eq!(out.cost, simplex_cost(n, &c), "n={n}");
                }
                let a = vec![1.0; n];
                let r = EmdResult::from(out);
                assert_eq!(
                    super::super::tests::verify(&a, &a, &c, &r, 1e-12),
                    Ok(()),
                    "n={n}"
                );
                if n > 20 {
                    continue;
                }
                let before: f64 = (0..n).map(|i| c[i * n + w.x[i]]).sum();
                let trade = |w: &mut Work, p: usize, q: usize| {
                    let (xp, xq) = (w.x[p], w.x[q]);
                    (w.x[p], w.x[q], w.y[xp], w.y[xq]) = (xq, xp, q, p);
                };
                for p in 0..n {
                    for q in p + 1..n {
                        trade(&mut w, p, q);
                        let after: f64 = (0..n).map(|i| c[i * n + w.x[i]]).sum();
                        assert!(
                            !(after > before) || !w.certify(n, &c),
                            "n={n} kind={kind} {p} {q}"
                        );
                        trade(&mut w, p, q);
                    }
                }
            }
        }
    }

    #[test]
    fn a_drop_out_of_scale_is_not_applied() {
        // Row 0's costs are 1e-12, row 1's 1e6: the arc into row 1's column
        // from row 0 asks row 0 to drop by about 64ε · 1e6, far beyond
        // 2⁻³⁰ of row 0's own scale. Nothing drops; the exact checks certify.
        let c = [1e-12, 2e-12, 1e6, 1e6 + 1.0];
        let mut w = Work::new();
        let mut out = EmdSparse::default();
        assert_eq!(w.solve(2, &c, 1.0, &mut out), Outcome::Solved);
        assert_eq!((w.x[0], w.x[1]), (1, 0));
        assert!(w.delta[0] > SHIFT_MAX * (w.row_max[0] + w.u[0].abs()));
        assert_eq!(w.u[0], c[1] - w.v[1]);
    }

    #[test]
    fn prices_that_overflow_decline() {
        // Finite costs whose reduced costs overflow: the search finds no
        // column below +∞ and leaves the problem to the simplex.
        let c = [1.7e308, 1.7e308, -1.7e308, -1.7e308];
        let mut out = EmdSparse::default();
        assert_eq!(Work::new().solve(2, &c, 1.0, &mut out), Outcome::Declined);
        // costs at 2¹⁰²⁰ and above: the certificate does not take them
        let big = f64::from_bits((1023 + 1021) << 52);
        let c = [big, 0.0, 0.0, big];
        assert_eq!(Work::new().solve(2, &c, 1.0, &mut out), Outcome::Declined);
        // a potential or a column term at 2¹⁰²⁰ (costs below it): no certificate
        let half = f64::from_bits((1023 + 1019) << 52);
        let mut w = Work::new();
        w.prepare(1);
        (w.x[0], w.y[0], w.v[0], w.row_max[0]) = (0, 0, -half, half);
        assert!(!w.duals(1, &[half]));
        (w.u[0], w.hi[0], w.lo[0], w.q[0]) = (-half, 0.0, 0.0, 0.0);
        assert!(!w.columns(1, &[half], false));
    }

    #[test]
    fn non_finite_costs_are_reported() {
        // NaN or ±∞ in any lane of any row (the row maxima propagate NaN)
        for n in [1usize, 3, 4, 7] {
            for e in 0..n * n {
                for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut c = vec![1.0; n * n];
                    c[e] = bad;
                    let mut out = EmdSparse::default();
                    assert_eq!(Work::new().solve(n, &c, 0.5, &mut out), Outcome::NonFinite);
                }
            }
        }
    }

    #[test]
    fn buffers_are_reused_across_sizes() {
        // One work for problems of several sizes in turn: the same results as
        // fresh buffers.
        let mut w = Work::new();
        for (t, n) in [7usize, 2, 13, 13, 1, 9].into_iter().enumerate() {
            let mut next = rng(t as u64 + 3);
            let c: Vec<f64> = (0..n * n).map(|_| next()).collect();
            let (mut out, mut fresh) = (EmdSparse::default(), EmdSparse::default());
            assert_eq!(w.solve(n, &c, 0.25, &mut out), Outcome::Solved);
            assert_eq!(Work::new().solve(n, &c, 0.25, &mut fresh), Outcome::Solved);
            assert_eq!(
                (out.support, out.cost, out.u, out.v),
                (fresh.support, fresh.cost, fresh.u, fresh.v)
            );
        }
    }

    #[test]
    fn the_screen_never_passes_a_negative_arc() {
        // An arc (i, j) whose column belongs to row k: the screen's test as
        // `certify` makes it, against the exact sign of C_ij − u_i − C_kj +
        // u_k. Arcs tight, an ulp either side, around the screen's threshold
        // (both sides), or anywhere; magnitudes from 2⁻¹⁰⁶⁰ to 2¹⁰⁰⁰, the
        // potentials apart from the costs' scale or equal to each other.
        let mut next = rng(2026);
        let mut passed = [0; 6];
        for trial in 0..600_000 {
            let r: [f64; 10] = core::array::from_fn(|_| next());
            let mag = |t: usize| {
                let m = 2f64.powi(-1060 + (r[t] * 2060.0) as i32) * r[t + 1];
                if r[t + 2] < 0.5 {
                    m
                } else {
                    -m
                }
            };
            let (ckj, uk) = (mag(0), mag(3));
            let ui = if trial % 7 == 0 { uk } else { mag(6) };
            let (hi, lo) = two_sum(ckj, -uk);
            let base = ui + hi;
            let edge = (bound(ui) + K * (base.abs() + hi.abs())) * 2.0 * r[9];
            let case = trial % 6;
            let cij = match case {
                0 => base,
                1 => down(base),
                2 => -down(-base),
                3 => base + edge,
                4 => base - edge,
                _ => mag(1),
            };
            // every magnitude below 2¹⁰⁰², far from LIMIT
            let q = hi + (K * hi.abs() + 2.0 * lo.abs());
            if (cij - ui) - q >= bound(ui) + K * cij.abs() {
                passed[case] += 1;
                assert!(
                    sign4([cij, -ui, -ckj, uk]) > 0.0,
                    "{cij:e} {ui:e} {ckj:e} {uk:e}"
                );
            }
        }
        // the edge and the far arcs pass often enough to have been tried
        assert!(passed[3] > 10_000 && passed[5] > 10_000, "{passed:?}");
    }

    #[test]
    fn exact_sums_and_their_signs() {
        // 1 + 2⁻⁶⁰ − 1 − 2⁻⁶⁰ = 0 exactly; one ulp apart has the sign of the ulp
        let t = 2f64.powi(-60);
        assert_eq!(sign4([1.0, t, -1.0, -t]), 0.0);
        assert!(sign4([1.0, t, -1.0, -t / 2.0]) > 0.0);
        assert!(sign4([1e300, -1e300, -t, 0.0]) < 0.0);
        assert_eq!(approx3([1.0, t, -1.0]), t);
        assert_eq!(approx3([3.0, 0.1, -3.0]), 0.1);
    }
}
