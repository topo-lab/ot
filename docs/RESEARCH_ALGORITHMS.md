# Algorithm-selection memo: OT solvers for Rust/wasm (CPU) and WebGPU/WGSL (browser)

Date: 2026-09-14. Scope: discrete measures `a ∈ Δ_n` on points `x_i`, `b ∈ Δ_m` on `y_j`, cost `C_ij = c(x_i, y_j)` (default `|x−y|²`); target sizes n, m ≈ 10³ to 10⁵ on GPU, 10³ to 10⁴ on CPU. General reference for everything below: Peyré & Cuturi, *Computational Optimal Transport*, FnT ML 2019, [arXiv:1803.00567](https://arxiv.org/abs/1803.00567).

## Status in this repo

| Section | Implementation | Notes |
|---|---|---|
| A. Entropic OT / Sinkhorn | `crates/ot-core/src/sinkhorn.rs`, `kernel.rs` | stabilised kernel scaling with absorption (A.2) by default, log-domain sweeps as fallback, ε-scaling with cheap warm-start levels, `Method::Dense`, symmetric fixed point for `OT_ε(a,a)`, Sinkhorn divergence (transport-cost and dual forms) |
| B.1 Network simplex | `crates/ot-core/src/emd.rs` | block-search pivot over vectorised row segments, greedy feasible forest under a zero-cost artificial root (diagonal basis for diagrams), integer masses, pivots certified by exact cycle sums, strongly feasible trees, LP-duality certificate in tests |
| B.2 to B.4 Auction, JV, IPOT/PDOT | not yet implemented | roadmap M2/M3 |
| C. Semi-discrete | not yet implemented | roadmap M2 |
| D. Unbalanced | `crates/ot-core/src/unbalanced.rs` | KL reach, damped updates on the stabilised kernel |
| E. Barycenters | `crates/ot-core/src/barycenter.rs` | IBP fixed support + Janati et al. debiasing |
| F. 1-D and sliced | `crates/ot-core/src/one_d.rs` | quantile merge, sliced with caller-supplied directions |
| G. Gromov-Wasserstein | `crates/ot-core/src/gromov.rs`, `linalg.rs` | entropic projected gradient with register-tiled products and warm-started inner solves, experimental |
| H. Dynamic OT | not yet implemented | pointers only |
| I. Persistence-diagram OT | `crates/ot-core/src/persistence.rs` | exact `W_q` (diagonal-augmented network simplex, B.1) and exact bottleneck (candidate search, k-d tree matching); entropic PD-OT and Fréchet means not yet |
| GPU Sinkhorn | `packages/ot-wasm/gpu/sinkhorn.wgsl` | on-the-fly cost, log-domain, online LSE with 64 threads per row and a workgroup reduction |

Notation used throughout: potentials `f ∈ R^n`, `g ∈ R^m`; `LSE_j(z_j) = log Σ_j exp(z_j)`; `softmin_ε,j(z_j) = −ε LSE_j(−z_j/ε)`.

## A. Entropic OT / Sinkhorn

### A.1 Base algorithm (Cuturi 2013)

Cuturi, "Sinkhorn Distances: Lightspeed Computation of Optimal Transport", NeurIPS 2013, [arXiv:1306.0895](https://arxiv.org/abs/1306.0895).

Problem: `OT_ε(a,b) = min_{P1=a, Pᵀ1=b} ⟨C,P⟩ + ε KL(P | a⊗b)`. Optimum has the form `P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)`; equivalently `P = diag(u) K diag(v)`, `K = exp(−C/ε)`, `u = a·exp(f/ε)`, `v = b·exp(g/ε)`.

Standard-domain iteration (only for ε/‖C‖∞ ≳ 10⁻²; never use in production):
```
u ← a / (K v);   v ← b / (Kᵀ u)
```

Log-domain iteration (the one to implement; convention of Feydy et al./GeomLoss):
```
f_i ← −ε · LSE_j( log b_j + (g_j − C_ij)/ε )        // row half-step
g_j ← −ε · LSE_i( log a_i + (f_i − C_ij)/ε )        // column half-step
```
At convergence `OT_ε(a,b) = ⟨a,f⟩ + ⟨b,g⟩` (the ε(1−ΣP) term vanishes once P has the right marginals). Marginal residual after the g-step: `r_i = Σ_j P_ij − a_i = a_i·(exp( (f_i + ε LSE_j(log b_j + (g_j−C_ij)/ε))/ε ) − 1)`, i.e. the row-LSE you compute for the next f-step gives you the residual of the current iterate for free.

Convergence: linear (Hilbert-metric contraction, Franklin-Lorenz), rate degrades like `1 − O(exp(−‖C‖∞/ε))` in the worst case; practical iteration count is `O(‖C‖∞/ε)` with ε-scaling. Complexity per iteration `O(nm)` (or `O(nm·d)` on the fly). Recent theory: sharp `O(1/k)` rate for the objective via local analysis, [arXiv:2606.28973](https://arxiv.org/pdf/2606.28973); exponential convergence under semiconcavity, [arXiv:2412.09235](https://arxiv.org/pdf/2412.09235).

Stopping criteria (choose one, evaluate every k=10 to 20 iterations to avoid GPU readback):
- `‖P1 − a‖₁ ≤ tol` (typ. 10⁻³ to 10⁻⁶ relative), computed from the LSE above;
- `‖f_new − f‖∞ ≤ tol·ε` (potential stagnation; scale-free).
Note that after the g-step the column marginal is exact, so always test the other marginal.

### A.2 Log-domain stabilisation, ε-scaling, sparsity (Schmitzer 2019)

Schmitzer, "Stabilized Sparse Scaling Algorithms for Entropy Regularized Transport Problems", SIAM J. Sci. Comput. 41(3) 2019, [arXiv:1610.06519](https://arxiv.org/abs/1610.06519).

- Absorption: run standard-domain with `u, v` but keep "absorbed" duals `(f, g)`; when `max(|log u|, |log v|) > τ` set `f ← f + ε log u`, `g ← g + ε log v`, `u = v = 1`, and rebuild `K̃_ij = exp((f_i + g_j − C_ij)/ε)`. This is what makes small ε feasible with stored kernels. On GPU with on-the-fly kernels, the pure log-domain form above is simpler and equally stable; absorption only matters if you cache `K̃`.
- ε-scaling: geometric schedule `ε_k = ε_0 λ^k` (λ typically 0.5 in ε or 0.5 to 0.7 in `ε^{1/p}`), warm-starting `(f,g)` at each level. Reduces the total iteration count from `O(‖C‖∞/ε)` to roughly `O(log(‖C‖∞/ε))` levels × a few dozen iterations each.
- Sparse truncation: at each ε keep only entries with `f_i + g_j − C_ij ≥ −θ·ε` (θ ≈ 10 to 20); combined with a coarse-to-fine hierarchy this is the CPU route to n ≈ 10⁵ with small ε. Related earlier work for exact OT: Schmitzer, "A sparse multiscale algorithm for dense optimal transport", JMIV 56 (2016), [arXiv:1510.05466](https://arxiv.org/abs/1510.05466) (see §B).

Numerical pitfalls: never form `exp(−C/ε)` directly for ε/‖C‖∞ < 10⁻²; entries of `K̃` can still under/overflow between absorptions if τ is too large (use τ ≈ 10² to 10³ in f64, ≈ 20 to 50 in f32).

### A.3 Greenkhorn (Altschuler, Weed, Rigollet 2017)

"Near-linear time approximation algorithms for optimal transport via Sinkhorn iteration", NeurIPS 2017, [arXiv:1705.09634](https://arxiv.org/abs/1705.09634). Greedy coordinate version: maintain row/column marginals `r = P1`, `c = Pᵀ1`; pick the single row or column with the largest `ρ(a_i, r_i)` or `ρ(b_j, c_j)` where `ρ(x,y) = y − x + x log(x/y)`, and rescale only that row/column (`O(n+m)` per step). Complexity bound `Õ(n²‖C‖∞²/δ²)` for a δ-approximate unregularised OT (Lin, Ho, Jordan 2019, [arXiv:1901.06482](https://arxiv.org/abs/1901.06482)), same as Sinkhorn. Not GPU-friendly (sequential argmax + single-row update); relevant only as a CPU variant for highly non-uniform problems. Skip for MVP.

### A.4 Multiscale / annealed Sinkhorn, Sinkhorn divergences (Feydy et al. 2019)

Feydy, Séjourné, Vialard, Amari, Trouvé, Peyré, "Interpolating between Optimal Transport and MMD using Sinkhorn Divergences", AISTATS 2019, [arXiv:1810.08278](https://arxiv.org/abs/1810.08278); Feydy, PhD thesis *Geometric data analysis, beyond convolutions* (Paris-Saclay 2020, [pdf](https://www.jeanfeydy.com/geometric_data_analysis.pdf)); GeomLoss API doc ([kernel-operations.io](https://www.kernel-operations.io/geomloss/api/pytorch-api.html)).

Debiased Sinkhorn divergence:
```
S_ε(a,b) = OT_ε(a,b) − ½ OT_ε(a,a) − ½ OT_ε(b,b)
         = ⟨a, f − p⟩ + ⟨b, g − q⟩
```
where `p` is the symmetric potential of `a` (fixed point of `p_i = −ε LSE_j(log a_j + (p_j − C^{aa}_ij)/ε)`) and `q` likewise for `b`. Properties: `S_ε ≥ 0`, `S_ε(a,b)=0 ⇔ a=b`, metrises weak convergence, interpolates OT (ε→0) and MMD with kernel `−C` (ε→∞). Gradient w.r.t. `a`: `f − p` (up to the ε-scaling extrapolation). Symmetric problems converge faster with the averaged update `p ← ½(p + (−ε LSE_j(log a_j + (p_j − C_ij)/ε)))` (plain alternation oscillates).

ε-scaling as implemented in GeomLoss: `ε = blur^p`, schedule from `diameter^p` down to `blur^p` with ratio `scaling` on the length scale `ε^{1/p}` (default 0.5; `>0.9` for accuracy, `<0.4` for speed), one Sinkhorn iteration per level for the three coupled problems (ab, aa, bb) in lockstep, plus a final full pass at the target ε. Number of levels `≈ log(diameter/blur)/log(1/scaling)`. Multiscale backend: cluster points at each level, evaluate the kernel block-sparsely with truncation `truncate·ε^{1/p}` (default 5 standard deviations); scales to 10⁶ points in low dimension. Annealed-Sinkhorn theory: Chizat 2024, [arXiv:2408.11620](https://arxiv.org/abs/2408.11620): with a single Sinkhorn step per level, the error splits into entropic `Θ(1/β_t)` and relaxation `Θ(β_t − β_{t−1})` (β=1/ε); the schedule-optimal rate is `β_t = Θ(√t)`; a "debiased annealed" modification removes most of the relaxation error and lets one run sweep the whole speed-accuracy front. Practically: use `scaling ≈ 0.7 to 0.9` if you want the final iterate to be close to the true OT_ε.

### A.5 "Online" kernel evaluation (KeOps style)

Charlier, Feydy, Glaunès, Collin, Durif, "Kernel Operations on the GPU, with Autodiff, without Memory Overflows", JMLR 22 (2021), [arXiv:2004.11127](https://arxiv.org/abs/2004.11127). The reduction `f_i ← −ε LSE_j(log b_j + (g_j − c(x_i,y_j))/ε)` is a "map-reduce over j with per-i state"; each thread (or subgroup) owns one `i`, tiles of `(y_j, g_j, log b_j)` are staged in shared memory, and the LSE is accumulated online (running max `m` and sum `s`):
```
z = log b_j + (g_j − c(x_i,y_j))/ε
if z > m: s = s·exp(m − z) + 1; m = z   else: s += exp(z − m)
f_i = −ε (m + log s)
```
Memory `O(n+m)`, no `n×m` buffer ever exists. Two 2026 papers do exactly this with modern tiling: FlashSinkhorn (Ye et al., [arXiv:2602.03067](https://arxiv.org/abs/2602.03067)) rewrites the log-domain update as row-wise LSE of "biased dot-product scores" `(f_i + g_j − |x_i|² − |y_j|² + 2⟨x_i,y_j⟩)/ε`, FlashAttention-style Triton kernels, ~32× forward / 161× end-to-end vs online baselines on A100; FastSinkhorn (Xiao, [arXiv:2605.00837](https://arxiv.org/abs/2605.00837)) uses warp-shuffle reductions + shared-memory tiling, robust to ε=10⁻⁴, 12× vs POT, 256 MB at n=m=8192. Also cuRegOT (Qiu 2026, [arXiv:2605.08793](https://arxiv.org/pdf/2605.08793)): Sinkhorn + sparse-plus-low-rank quasi-Newton on GPU. Caveat on the dot-product form: `|x|²+|y|²−2⟨x,y⟩` cancels catastrophically in f32 unless coordinates are centred and scaled to O(1); compute `|x−y|²` directly in the inner loop when d is small (2 to 3), which is our case.

### A.6 Overrelaxation and Anderson acceleration

Thibault, Chizat, Dossal, Papadakis, "Overrelaxed Sinkhorn-Knopp Algorithm for Regularized Optimal Transport", *Algorithms* 14(5):143 (2021), [arXiv:1711.01851](https://arxiv.org/abs/1711.01851). Update with ω ∈ [1,2):
```
u ← u^{1−ω} · (a / (K v))^{ω}      ⇔ in log domain:  f ← (1−ω) f + ω f_Sinkhorn
```
Convergence guaranteed for ω < 2 when combined with their Lyapunov safeguard (they use the KL-based Lyapunov function to shrink ω when a step would not decrease it); adaptive ω estimated from the observed contraction gives 2 to 5× fewer iterations at small ε. Cheap to add (one extra vector op) and GPU-trivial. See also "A note on overrelaxation in the Sinkhorn algorithm", [arXiv:2012.12562](https://arxiv.org/pdf/2012.12562).

Anderson acceleration (memory `m`≈3 to 5): keep residuals `r_k = T(x_k) − x_k`; solve the small least squares `min_α ‖Σ_i α_i r_{k−i}‖` s.t. `Σα_i = 1`; set `x_{k+1} = Σ_i α_i T(x_{k−i})`. Implemented in OTT-JAX ([ott/core/sinkhorn.py](https://github.com/google-research/ott/blob/master/ott/core/sinkhorn.py)); no global guarantees, occasionally unstable at very small ε (Thornton & Cuturi 2022, [arXiv:2206.07630](https://arxiv.org/abs/2206.07630), also show that a good initialisation, e.g. potentials from a 1-D/Gaussian surrogate, often beats acceleration). GPU cost: `m` extra vector pairs plus an `m×m` solve (do it on CPU after readback, or in one workgroup).

### A.7 Low-rank Sinkhorn (Scetbon, Cuturi, Peyré 2021)

"Low-Rank Sinkhorn Factorization", ICML 2021, [arXiv:2103.04776](https://arxiv.org/abs/2103.04776). Constrain `P = Q diag(1/g) Rᵀ`, `Q ∈ R^{n×r}, R ∈ R^{m×r}, g ∈ Δ_r`, `Q1 = a`, `R1 = b`. Mirror-descent (KL) on `(Q,R,g)` with step γ: form `ξ_Q = Q ∘ exp(−γ ∇_Q)`, etc., then a Dykstra-type projection onto the coupled constraints (`Q1=a`, `R1=b`, `Qᵀ1 = Rᵀ1 = g`), which is a small Sinkhorn on `r` columns. With a low-rank cost `C = ABᵀ` (squared Euclidean has rank d+2) the gradient costs `O((n+m) r (d + r))` per iteration. Memory `O((n+m)r)`. Use only when n,m ≫ 10⁵ or memory forbids `n×m` even on the fly; not an MVP item. Low-rank GW: §G.

### A.8 2024 to 2026 developments worth tracking

- Acc-Sinkhorn (Xu & Chen, May 2026, [arXiv:2605.30267](https://arxiv.org/abs/2605.30267)): bilevel view (row scaling = inner exact solve, column scaling = dual mirror-descent step) → Nesterov extrapolation of the column potentials, keeping the Sinkhorn form and per-iteration cost; `O(1/k²)` under a checkable stability condition, `Õ(n²/δ)` vs `Õ(n²/δ²)`, 10 to 30× at small ε. Drop-in for a GPU implementation: it is just extrapolation of `g`.
- Sparse Newton Sinkhorn (Tang, Shu, Ying, ICLR 2024, [arXiv:2401.12253](https://arxiv.org/pdf/2401.12253)) and Inexact Bregman Sparse Newton (2026, [arXiv:2603.07156](https://arxiv.org/abs/2603.07156)): sparsify the Hessian of the dual, CG-solve; quadratic local convergence. CPU-oriented; good for n ≤ 10⁴ when high accuracy at small ε is needed.
- Stable low-frequency modes ([arXiv:2506.14780](https://arxiv.org/abs/2506.14780)) and regularization scheduling ([arXiv:2207.00736](https://arxiv.org/pdf/2207.00736)): adaptive doubling of β=1/ε.
- Accelerated Sinkhorn for partial OT (ASPOT, 2026, [arXiv:2601.17196](https://arxiv.org/abs/2601.17196)).
- Sinkhorn as mirror descent: Mishchenko 2019, [arXiv:1909.06918](https://arxiv.org/abs/1909.06918); Sinkhorn Flow, [arXiv:2311.16706](https://arxiv.org/abs/2311.16706).
- Survey of sparsification techniques for Sinkhorn: Ouyang, *WIREs Comput. Stat.* 2026, [doi:10.1002/wics.70056](https://wires.onlinelibrary.wiley.com/doi/10.1002/wics.70056).
- Grid-specific: separable costs make the log-domain step separable too (`softmin` over x then over y), giving `O(N^{1.5})` per iteration for N pixels; Toeplitz/FFT "Fast Sinkhorn" for W₁ on grids (Liao et al., [arXiv:2202.10042](https://arxiv.org/abs/2202.10042)).

GPU parallelisability summary: Sinkhorn/ε-scaling/overrelaxation/Acc-Sinkhorn/debiasing are all "two dense reductions per iteration", ideal. Greenkhorn, sparse-Newton and multiscale truncation are CPU algorithms.

## B. Exact discrete OT

### B.1 Network simplex

Orlin, "A polynomial time primal network simplex algorithm for minimum cost flows", Math. Program. 78 (1997) 109-129, [doi:10.1007/BF02614365](https://doi.org/10.1007/BF02614365). Bonneel, van de Panne, Paris, Heidrich, "Displacement Interpolation Using Lagrangian Mass Transport", SIGGRAPH Asia 2011 / ACM TOG 30(6), [doi:10.1145/2070781.2024192](https://dl.acm.org/doi/10.1145/2070781.2024192); code [github.com/nbonneel/network_simplex](https://github.com/nbonneel/network_simplex) (a memory-slimmed port of LEMON's `network_simplex.h`, also the core of POT's `ot.emd`).

Model: bipartite graph, n supply nodes (`a_i`), m demand nodes (`b_j`), nm arcs with cost `C_ij`, capacity ∞. Implementation notes (Bonneel/LEMON):
- Basis = spanning tree on n+m nodes stored with parent / pred-arc / thread / rev-thread / depth (or subtree size) arrays; node potentials π; arc state ∈ {lower, tree}.
- Pivot rule: block search: scan a block of `≈ √(#arcs)` consecutive arcs from a rotating start, pick the most negative reduced cost `C_ij − π_i + π_j`; this is the rule that makes it behave like `O(n²)` in practice.
- Entering arc closes a cycle in the tree; find the join node via depth, find the leaving arc as the min residual along the two tree paths, push Δ, update potentials on the smaller subtree by walking the thread index.
- Use f64 for costs/flows (or integers with rescaled masses); force `Σa = Σb` exactly (rescale and fix the last entry) or the solver reports infeasibility; set a max-pivot cap.
- Memory: per arc ~ cost (8) + flow (8) + state (1) + endpoints (8 or implicit) → 17 to 25 B. n=m=4·10³: 1.6·10⁷ arcs ≈ 300 to 400 MB in a wasm32 heap, near the practical ceiling for a tab. n=m=10⁴: 10⁸ arcs ≈ 2 to 2.5 GB → infeasible dense in the browser.
- 2025: BCDNS (Li & Yamashita, [arXiv:2506.21231](https://arxiv.org/abs/2506.21231)) restricts each pivot search to a block of `sN` arcs while reusing the basis, exact termination, up to tens× vs classic NS, memory below Sinkhorn's; the natural upgrade path for CPU NS.

### B.2 Auction algorithm

Bertsekas, "The auction algorithm: A distributed relaxation method for the assignment problem", Ann. Oper. Res. 14 (1988), [doi:10.1007/BF02186476](https://doi.org/10.1007/BF02186476); Bertsekas & Castañon, "The auction algorithm for the transportation problem", Ann. Oper. Res. 20 (1989), [doi:10.1007/BF02216923](https://doi.org/10.1007/BF02216923); tutorial [Interfaces 20(4) 1990](https://pubsonline.informs.org/doi/10.1287/inte.20.4.133).

Assignment with values `v_ij = −C_ij`, prices `p_j`. Iterate until all persons assigned:
- Bidding (parallel over unassigned i): `j* = argmax_j (v_ij − p_j)`, `w_i = second best value`, bid `β_i = p_{j*} + (v_{ij*} − p_{j*}) − w_i + ε`.
- Assignment (parallel over objects with bids): give j to the highest bidder, `p_j ← max bid`; displaced person becomes unassigned.
- ε-complementary slackness ⇒ at termination the assignment is within `nε` of optimal; with integer costs and `ε < 1/n` it is optimal. Use ε-scaling: start ε ≈ `max|v|/ 5`, divide by 4 to 7 per round, warm-start prices.
- Transportation problem (Bertsekas-Castañon): integerise supplies/demands (scale by 2^k and round; error ≤ n·2^{−k}·‖C‖∞), treat each unit as a "person" with similar-person grouping to keep memory `O(n+m)`.
- GPU: the Jacobi bidding phase is embarrassingly parallel; GPU auction dates to Vasconcelos & Rosenhahn (EMMCVPR 2009); GPU Hungarian: Date & Nagi, *Parallel Computing* 57 (2016), [doi:10.1016/j.parco.2016.05.012](https://www.sciencedirect.com/science/article/abs/pii/S016781911630045X). On WebGPU the bidding phase is a row-argmax (same kernel shape as Sinkhorn's row reduction); assignment needs `atomicMax` on packed `(bid_bits << 32 | bidder)`, doable with `atomic<u32>` on a quantised bid.
- Pitfalls: price wars when many persons want few objects (exponential in worst case, mitigated by ε-scaling); floating-point ties: quantise costs to integers.

### B.3 Assignment: Hungarian / Jonker-Volgenant

Jonker & Volgenant, "A shortest augmenting path algorithm for dense and sparse linear assignment problems", *Computing* 38 (1987) 325-340, [doi:10.1007/BF02278710](https://doi.org/10.1007/BF02278710); modern rectangular variant used by SciPy: Crouse, IEEE TAES 52(4) 2016, [doi:10.1109/TAES.2016.140952](https://doi.org/10.1109/TAES.2016.140952). `O(n³)` worst case, in practice fast to n ≈ 5·10³ on CPU with column-reduction + augmenting rows, needs the dense `n×n` cost (f64 8 B/entry: 10⁴×10⁴ = 800 MB → too big; f32 = 400 MB borderline). Sequential (Dijkstra-like augmentations), not for GPU.

### B.4 Sinkhorn-shaped routes to exactness (GPU-friendly)

- IPOT (Xie, Wang, Wang, Zha, UAI 2019, [arXiv:1802.04307](https://arxiv.org/abs/1802.04307)): proximal point `P^{k+1} = argmin ⟨C,P⟩ + β KL(P | P^k)`, solved inexactly by 1 to few Sinkhorn steps with kernel `K ∘ P^k` (i.e. `K^{(k)}_ij = P^k_ij exp(−C_ij/β)`); converges to the exact plan for any β; same per-iteration cost and kernel structure as Sinkhorn; needs `P` stored (`n×m`) or recomputed as a rank-accumulated log-kernel (`log P^k = Σ_k (f^k_i + g^k_j)/β − k·C_ij/β`: with on-the-fly cost you only store the running sums of potentials, so memory stays `O(n+m)`; a very nice property for WebGPU). Slow tail: needs many outer iterations for high accuracy.
- PDOT (Lu & Yang, July 2024, [arXiv:2407.19689](https://arxiv.org/html/2407.19689)): restarted PDHG (PDLP-family) specialised to the OT LP, matrix-free (`P`, potentials, `C` only), GPU solver, `Õ(mn(m+n)^{1.5} log(1/δ))`, competitive with Gurobi's NS and much more accurate than Sinkhorn. Relationship to cuPDLP/HPR-LP: [arXiv:2509.23903](https://arxiv.org/html/2509.23903v1). Per iteration: one `C − f⊕g` evaluation and two marginal reductions, exactly the Sinkhorn kernel shape, but requires storing `P` (`n×m` f32) unless the cost is recomputed and `P` is kept sparse.
- DROT (Lindbäck, Wang, Johansson, NeurIPS 2023, [arXiv:2305.18483](https://arxiv.org/abs/2305.18483)): Douglas-Rachford splitting for OT with general (incl. sparse/quadratic) regularisers, GPU-oriented, global guarantees.
- Quadratic regularisation gives sparse plans without entropic blur: Blondel, Seguy, Rolet, AISTATS 2018, [arXiv:1710.06276](https://arxiv.org/abs/1710.06276); sparsity theory [arXiv:2410.03353](https://arxiv.org/pdf/2410.03353), [arXiv:2604.00843](https://arxiv.org/pdf/2604.00843); sparsity-constrained OT (Liu, Puigcerver, Blondel, ICLR 2023, [arXiv:2209.15466](https://arxiv.org/abs/2209.15466)). Schatten-p, [arXiv:2510.11910](https://arxiv.org/pdf/2510.11910).
- Multiscale sparse exact OT: Schmitzer 2016 (JMIV) above: coarse solve → candidate arcs (shielding neighbourhoods) → NS on a sparse graph → verify reduced costs → add violating arcs. This is the only way to run NS at n=m=10⁴ in a browser.

("SPOT" in the literature is Sliced Partial OT, Bonneel & Coeurjolly, SIGGRAPH 2019, [doi:10.1145/3306346.3323021](https://doi.org/10.1145/3306346.3323021); see §D/§F.)

### B.5 Recommendation for exact OT, n ≈ 10³ to 10⁴, browser CPU

1. n·m ≤ ~2·10⁷ (n=m ≤ ~4500): network simplex in Rust (f64, block pivoting, implicit arc endpoints, on-the-fly cost to save 8 B/arc). Expect seconds. It is the reference everyone (POT) uses, so it doubles as the oracle for everything else.
2. Equal weights / assignment (any n ≤ 10⁴): auction with ε-scaling and a k-d-tree bid search (exactly what Hera does; reuse its structure), or LAPJV if the dense matrix fits.
3. General weights, n=m ≈ 10⁴: column-generation NS seeded by the entropic dual (run log-domain Sinkhorn at moderate ε, keep arcs with `f_i + g_j − C_ij ≥ −θε`, solve NS on that sparse graph, check all reduced costs in one `O(nm)` pass, add violators, repeat). Alternatively accept IPOT on the GPU (memory `O(n+m)`) if a 10⁻⁴-accurate plan is enough.
4. Do not plan on Hungarian/JV or dense NS at 10⁴ dense: memory, not time, kills them under wasm32.

## C. Semi-discrete OT

Papers: Aurenhammer, Hoffmann, Aronov, "Minkowski-type theorems and least-squares clustering", *Algorithmica* 20 (1998) 61-76, [doi:10.1007/PL00009187](https://doi.org/10.1007/PL00009187); Mérigot, "A multiscale approach to optimal transport", *CGF* 30(5) (2011) 1583-1592, [doi:10.1111/j.1467-8659.2011.02032.x](https://doi.org/10.1111/j.1467-8659.2011.02032.x); Lévy, "A numerical algorithm for L2 semi-discrete optimal transport in 3D", *ESAIM: M2AN* 49(6) (2015), [arXiv:1409.1279](https://arxiv.org/abs/1409.1279); Kitagawa, Mérigot, Thibert, "Convergence of a Newton algorithm for semi-discrete optimal transport", *JEMS* 21(9) (2019) 2603-2651, [arXiv:1603.05579](https://arxiv.org/abs/1603.05579).

Setting: source μ with density ρ on a domain Ω (image, mesh, tetrahedra), target `ν = Σ_i ν_i δ_{y_i}`. For `c = |x−y|²` the optimal map sends each Laguerre (power) cell `Lag_i(ψ) = {x : |x−y_i|² − ψ_i ≤ |x−y_j|² − ψ_j ∀j}` to `y_i` (AHA 1998). The weights ψ solve the concave dual:
```
Φ(ψ) = Σ_i ν_i ψ_i + ∫_Ω min_i ( |x−y_i|² − ψ_i ) ρ(x) dx
∂Φ/∂ψ_i     = ν_i − μ(Lag_i(ψ))                                    // want 0
∂²Φ/∂ψ_i∂ψ_j = ∫_{Lag_i ∩ Lag_j} ρ(x) / (2|y_i − y_j|) dH^{d−1}(x)   (i≠j),   ∂²Φ/∂ψ_i² = −Σ_{j≠i} ∂²Φ/∂ψ_i∂ψ_j
```
The Hessian is a weighted graph Laplacian (negative semidefinite, kernel = constants) on the power-diagram adjacency; drop one weight (fix `ψ_0 = 0`) to make it definite.

Damped Newton (KMT 2019, Alg. 1): start from ψ⁰ with all cells of positive mass (ψ⁰=0 works if all Voronoi cells have mass); `ε₀ = ½ min(min_i ν_i, min_i μ(Lag_i(ψ⁰)))`. Loop: solve `D²Φ(ψ^k) d = −∇Φ(ψ^k)` (sparse SPD after gauge fixing; CG with Jacobi/IC preconditioner, or sparse Cholesky); `τ = 1`; while `min_i μ(Lag_i(ψ^k + τ d)) < ε₀` or `‖∇Φ(ψ^k + τd)‖ > (1 − τ/2)‖∇Φ(ψ^k)‖`, halve τ; `ψ^{k+1} = ψ^k + τ d`. Theorem: for ρ bounded below on a connected domain (plus regularity/twist assumptions on c) the number of damped steps is bounded, then convergence is locally quadratic. In practice 10 to 30 Newton steps to 10⁻¹⁰ residual.

Multiscale (Mérigot 2011): hierarchical clustering of `{y_i, ν_i}` (k-means / Lloyd), solve coarse-to-fine, initialise child weights from the parent's; reduces damped steps dramatically. Lévy 2015: μ piecewise-linear on tets, "restricted power diagram" = Laguerre cells clipped by tetrahedra, exact integration of cell masses and Hessian facet integrals; Geogram implements exactly this (`OptimalTransportMap`).

Our Geogram-in-wasm engine (tda-wasm): compute the regular triangulation of the lifted points `(y_i, |y_i|² − ψ_i)`; its dual is the power diagram; Geogram's exact predicates avoid the "hidden point" instabilities when weights vary a lot. What we must add: (i) clipping of cells against the domain (2-D: polygon clipping per pixel region or exact against the image rectangle; 3-D: against tets), (ii) mass and centroid integrals of ρ per cell (piecewise-constant on pixels: exact polygon-area integration per pixel is simplest; or supersampled quadrature), (iii) facet integrals for the Hessian, (iv) a sparse SPD solve. Pitfalls: any cell with zero mass makes the Hessian singular; that is what the KMT damping prevents; degenerate/cocircular configurations need the exact predicates; weights should be re-centred (`ψ ← ψ − mean ψ`) each step.

GPU: the Newton outer loop is CPU (triangulation), but cell-mass integration is GPU-friendly by rasterisation: Basselin et al., "Restricted Power Diagrams on the GPU", *CGF* 40(2) 2021, [doi:10.1111/cgf.142610](https://onlinelibrary.wiley.com/doi/abs/10.1111/cgf.142610); "Scalable GPU construction of 3D Voronoi and power diagrams" (Taveira et al., SIGGRAPH 2026, [arXiv:2605.06408](https://arxiv.org/abs/2605.06408), cell clipping with directional culling, no homogeneity assumption). Giga-scale distributed variant: Lévy, Ray, Mérigot, Leclerc, JCP 2025, [arXiv:2406.04192](https://arxiv.org/abs/2406.04192). For a 2-D image source you can also skip triangulation entirely: rasterise the power diagram per pixel (`argmin_i |x−y_i|² − ψ_i` via a tiled reduction) to get masses, and use quasi-Newton/L-BFGS on Φ; no Hessian facets needed, all on GPU; less robust than Newton but trivial to write. Entropic semi-discrete alternative (stochastic dual ascent with decreasing ε): [arXiv:2510.27340](https://arxiv.org/pdf/2510.27340).

## D. Unbalanced OT

Chizat, Peyré, Schmitzer, Vialard, "Scaling algorithms for unbalanced optimal transport problems", *Math. Comp.* 87 (2018) 2563-2609, [arXiv:1607.05816](https://arxiv.org/abs/1607.05816). Problem with KL marginal penalties (`ρ₁, ρ₂` = "reach"):
```
min_P ⟨C,P⟩ + ε KL(P | a⊗b) + ρ₁ KL(P1 | a) + ρ₂ KL(Pᵀ1 | b)
```
Scaling updates: `u ← (a/(Kv))^{ρ₁/(ρ₁+ε)}`, `v ← (b/(Kᵀu))^{ρ₂/(ρ₂+ε)}`. Log domain (same convention as §A):
```
f_i ← −(ρ₁/(ρ₁+ε)) · ε · LSE_j( log b_j + (g_j − C_ij)/ε )
g_j ← −(ρ₂/(ρ₂+ε)) · ε · LSE_i( log a_i + (f_i − C_ij)/ε )
```
i.e. balanced update times the damping `1/(1+ε/ρ)`. ρ→∞ recovers balanced; ρ→0 gives the trivial plan. Contraction is strictly faster than balanced (rate ≤ ρ/(ρ+ε)), so unbalanced problems are numerically easier. Other penalties (TV, range constraints) become clipping "proxdiv" operators in the same framework (Table 1 of the paper). Total mass: `m(P) = Σ_ij P_ij`, computed as one more reduction. Convergence criterion: the fixed-point residual of `f` (marginals are no longer prescribed).

Sinkhorn divergences for unbalanced OT: Séjourné, Feydy, Vialard, Trouvé, Peyré, [arXiv:1910.12958](https://arxiv.org/abs/1910.12958) (2019; journal version 2023):
```
S_{ε,ρ}(a,b) = OT_{ε,ρ}(a,b) − ½ OT_{ε,ρ}(a,a) − ½ OT_{ε,ρ}(b,b) + (ε/2)(m(a) − m(b))²
```
positive-definite and metrising. Faster solver: translation-invariant Sinkhorn + 1-D Frank-Wolfe, Séjourné, Vialard, Peyré, AISTATS 2022, [arXiv:2201.00730](https://arxiv.org/pdf/2201.00730) (removes the slow "mass mode"; recommended if we implement unbalanced seriously; TI-Sinkhorn is a scalar correction per iteration).

Exact unbalanced via min-cost flow: for linear penalties (TV / partial OT with a per-unit price λ for creating or destroying mass) add a reservoir node connected to every supply node with cost λ and to every demand node with cost λ (or 0 and a mass constraint for partial OT with fixed transported mass `s`); then run NS unchanged. KL penalties are convex-cost flows: not an LP; approximate by piecewise-linear costs, or solve the dual by Frank-Wolfe (above). Partial OT references: Chapel, Alaya, Gasso, NeurIPS 2020 ([arXiv:2002.08276](https://arxiv.org/abs/2002.08276)); 1-D partial OT in quasi-linear time: SPOT (Bonneel & Coeurjolly 2019) and Bai et al., "Sliced optimal partial transport", CVPR 2023 ([arXiv:2212.08049](https://arxiv.org/abs/2212.08049)); accelerated Sinkhorn for POT, [arXiv:2601.17196](https://arxiv.org/abs/2601.17196).

GPU: identical kernels to §A with a scalar damping; TI correction is one reduction.

## E. Wasserstein barycenters

Cuturi & Doucet, "Fast Computation of Wasserstein Barycenters", ICML 2014, [arXiv:1310.4375](https://arxiv.org/abs/1310.4375). Fixed support: (sub)gradient of `Σ_k λ_k OT_ε(p, b_k)` w.r.t. `p` is `Σ λ_k f_k` (dual potentials) → projected/mirror descent on the simplex. Free support (Algorithm 2): alternate (i) `P_k ← OT-plan(p on X, b_k on Y_k)` for all k, (ii) barycentric projection `x_i ← Σ_k λ_k (Σ_j P^k_ij y^k_j) / p_i` (for quadratic cost this is the exact Newton step with unit Hessian); converges to a local minimum; with Sinkhorn plans use the entropic (blurred) barycentric projection. Free-support hardness and stochastic fixed-point variants: [arXiv:2505.24384](https://arxiv.org/pdf/2505.24384); a 2025 survey of discrete barycenter algorithms, [arXiv:2511.04607](https://arxiv.org/html/2511.04607).

Benamou, Carlier, Cuturi, Nenna, Peyré, "Iterative Bregman projections for regularized transportation problems", *SISC* 37(2) 2015, [arXiv:1412.5154](https://arxiv.org/abs/1412.5154). Fixed-support entropic barycenter via IBP (K symmetric, `v_k = 1` initially):
```
for k:  u_k ← b_k / (K v_k)
        p   ← Π_k ( v_k ∘ Kᵀ u_k )^{λ_k}         // weighted geometric mean = KL projection onto "equal column marginals"
for k:  v_k ← p / (Kᵀ u_k)
```
(Benamou et al./Peyré-Cuturi print `p = Π_k (Kᵀu_k)^{λ_k}`; POT's `ot.bregman.barycenter` keeps the `v_k` factor as above; both converge to the same fixed point; test against POT.) Log domain: `log p = Σ_k λ_k [ log v_k + log(Kᵀ u_k) ]`, each `log(Kᵀu_k)` an LSE. Cost per iteration: `2K` kernel applications; all K problems are independent → batch them in one dispatch.

Debiased barycenters: Janati, Cuturi, Gramfort, ICML 2020, [arXiv:2006.02575](https://arxiv.org/abs/2006.02575). Minimise `Σ λ_k S_ε(p, b_k)` instead; Algorithm 1 adds one vector `d` (init 1):
```
u_k ← b_k / (K v_k);   p ← d ∘ Π_k (Kᵀ u_k)^{λ_k};   v_k ← p / (Kᵀ u_k);   d ← sqrt( d ∘ p / (K d) )
```
Removes the entropic blur/shrinkage of IBP barycenters at the same cost; converges at the same rate. Recommended default.

Convolutional Wasserstein (Solomon, de Goes, Peyré, Cuturi, Butscher, Nguyen, Du, Guibas, SIGGRAPH 2015, ACM TOG 34(4), [doi:10.1145/2766963](https://doi.org/10.1145/2766963)): on grids/meshes replace `K v` by the heat kernel `H_t v`, since `exp(−d²/ε) ≈ (4πt)^{d/2} H_t` with `ε = 4t` (Varadhan). On an image the heat kernel is a separable Gaussian blur with `σ² = ε/2` → each Sinkhorn half-step is two 1-D convolutions, `O(N)` for N pixels instead of `O(N²)`. On a mesh, `H_t ≈ (I + (t/m) L)^{−m}` with the cotangent Laplacian L, prefactorised once (Cholesky) or CG on GPU. The same substitution gives barycenters, propagation, and "Wasserstein" interpolation on grids. Pitfalls: this is standard-domain Sinkhorn (convolution is linear in `u`) → the usual under/overflow floor; use ε/diam² ≳ 10⁻³ in f32, or use the separable log-domain step (soft-min along x, then along y), which is exact for separable costs and stable at small ε at `O(N^{1.5})` cost (§A.8). Mesh heat kernels are only approximately positive; clamp. Very relevant for image barycenters/colour transfer in the browser: separable blur is the easiest high-throughput WebGPU kernel there is.

## F. Sliced and projection methods

Rabin, Peyré, Delon, Bernot, "Wasserstein barycenter and its application to texture mixing", SSVM 2011, LNCS 6667, [doi:10.1007/978-3-642-24785-9_37](https://doi.org/10.1007/978-3-642-24785-9_37); Bonneel, Rabin, Peyré, Pfister, "Sliced and Radon Wasserstein barycenters of measures", JMIV 51 (2015) 22-45, [doi:10.1007/s10851-014-0506-3](https://doi.org/10.1007/s10851-014-0506-3).

1-D closed form (the primitive): for `p ≥ 1`, `W_p^p(μ,ν) = ∫_0^1 |F_μ^{-1}(t) − F_ν^{-1}(t)|^p dt`. Equal weights, n = m: sort both, `W_p^p = (1/n) Σ_i |x_(i) − y_(i)|^p`. General weights: sort, take cumulative masses, merge the two breakpoint lists (`O((n+m) log)`), and sum `|x_(k) − y_(l)|^p · (overlap of mass intervals)`. The optimal plan is monotone; for W₁ also `∫|F_μ − F_ν| dx`.

Sliced: `SW_p^p = ∫_{S^{d−1}} W_p^p(θ_# μ, θ_# ν) dσ(θ)` ≈ average over L random θ (typ. 50 to 500). Cost `O(L (n+m) log(n+m))`, memory `O(L(n+m))`. Max-sliced (Deshpande et al., CVPR 2019, [arXiv:1904.05877](https://arxiv.org/abs/1904.05877)): `max_θ W_p(θ_#μ, θ_#ν)`, gradient ascent on θ (gradient of the 1-D cost w.r.t. θ is closed-form from the sorted pairs). Generalized sliced (Kolouri et al., NeurIPS 2019, [arXiv:1902.00434](https://arxiv.org/abs/1902.00434)): replace linear projections by nonlinear "defining functions" (polynomial, circular). Sliced partial OT: SPOT (Bonneel & Coeurjolly 2019). Sliced GW: §G.

GPU: projections = one matmul `X Θᵀ` (n×L); sorting per slice = batched sort of L segments. WebGPU options: bitonic sort in workgroup memory for ≤ 4096 keys per slice (fits the 16 KiB workgroup budget: 4096 f32) and a multi-pass bitonic for larger; radix sort ports exist ([kishimisu/WebGPU-Radix-Sort](https://github.com/kishimisu/WebGPU-Radix-Sort)); Onesweep-style decoupled look-back assumes a fixed 32-wide subgroup and forward-progress guarantees WebGPU does not give, see Linebender's notes ([linebender.org/wiki/gpu/sorting](https://linebender.org/wiki/gpu/sorting/)). Sort `(key=float-flipped u32, value=index)` pairs so weights follow. On CPU: `sort_unstable_by` on f32 keys, trivially parallel over slices with rayon.

Sliced Wasserstein is the first thing to ship: no ε, no convergence loop, exact oracle.

## G. Gromov-Wasserstein

Mémoli, "Gromov-Wasserstein distances and the metric approach to object matching", *FoCM* 11 (2011) 417-487, [doi:10.1007/s10208-011-9093-5](https://doi.org/10.1007/s10208-011-9093-5). `GW_p^p = min_{P∈Π(a,b)} Σ_{i,k,j,l} |D_ik − D'_jl|^p P_ij P_kl`, a non-convex QP.

Peyré, Cuturi, Solomon, "Gromov-Wasserstein averaging of kernel and distance matrices", ICML 2016, [PMLR 48](https://proceedings.mlr.press/v48/peyre16.html). Key identity (Prop. 1): for `L(a,b) = f₁(a) + f₂(b) − h₁(a)h₂(b)` (p=2: `f₁(a)=a², f₂(b)=b², h₁(a)=a, h₂(b)=2b`),
```
(L(D,D') ⊗ P)_ij = [f₁(D) p]_i + [f₂(D') q]_j − [h₁(D) P h₂(D')ᵀ]_ij ,   p = P1, q = Pᵀ1
```
so the gradient tensor costs `O(n²m + nm²)` (two matmuls), not `O(n²m²)`. Entropic GW by KL-proximal / mirror descent:
```
P^{t+1} = argmin_{P∈Π(a,b)} ⟨ L⊗P^t, P ⟩ + ε KL(P | P^t)      (proximal: kernel  P^t ∘ exp(−L⊗P^t/ε))
       or ⟨ L⊗P^t, P ⟩ + ε KL(P | a⊗b)                       (projected gradient: kernel exp(−L⊗P^t/ε))
```
each solved by Sinkhorn. Implementation note: POT's `gwggrad` returns `2·(L⊗P)` (the true gradient of the quadratic objective); `gromov.rs` does the same so that ε means the same thing in both. Exact GW / fused GW (Vayer, Chapel, Flamary, Tavenard, Courty, "Optimal Transport for structured data with application on graphs", ICML 2019, [arXiv:1811.02834](https://arxiv.org/abs/1811.02834)): objective `(1−α)⟨M,P⟩ + α ⟨L⊗P, P⟩`; Frank-Wolfe: gradient `G = (1−α) M + 2α (L⊗P)`; direction `P' = EMD(a, b, G)` (network simplex); exact line search `γ* ∈ [0,1]` from the quadratic `Q(γ) = objective((1−γ)P + γP')` (closed form, POT `solve_linesearch`); `P ← (1−γ*)P + γ*P'`. Converges to a stationary point; result depends on the initialisation (`P⁰ = abᵀ` is the usual default; try several; symmetric shapes make the uniform coupling a fixed point). 2026: inexact projected-gradient with verifiable feasibility residuals and whole-sequence convergence, Liang & Yang, [arXiv:2605.04175](https://arxiv.org/abs/2605.04175).

Scale: low-rank GW (Scetbon, Peyré, Cuturi, ICML 2022, [arXiv:2106.01128](https://arxiv.org/abs/2106.01128)): low-rank couplings + low-rank distance matrices → linear time/memory; quantized GW (Chowdhury, Miller, Needham, ECML-PKDD 2021, [arXiv:2104.02013](https://arxiv.org/abs/2104.02013)): partition → GW on representatives → local matching; sampled GW (Kerdoncuff, Emonet, Sebban, *Mach. Learn.* 110 (2021), [doi:10.1007/s10994-021-06035-1](https://doi.org/10.1007/s10994-021-06035-1)): stochastic estimates of `L⊗P`; sliced GW (Vayer et al., NeurIPS 2019, [arXiv:1905.10124](https://arxiv.org/abs/1905.10124)); min generalized sliced GW (2026, [arXiv:2605.13753](https://arxiv.org/abs/2605.13753)); distance-matrix Wasserstein statistics (2026, [arXiv:2605.14981](https://arxiv.org/html/2605.14981)).

GPU: the proximal-entropic loop is two matmuls + a Sinkhorn per outer step, good; it needs `P` (`n×m`), `D` (`n×n`), `D'` (`m×m`) resident, so n,m ≲ 5000 under default WebGPU buffer limits; quantise first for larger. FW-based exact GW is CPU (NS inside).

## H. Dynamic OT and gradient flows (pointers only)

Benamou & Brenier, "A computational fluid mechanics solution to the Monge-Kantorovich mass transfer problem", *Numer. Math.* 84 (2000) 375-393, [doi:10.1007/s002110050002](https://doi.org/10.1007/s002110050002): `W₂² = min ∫∫ |v|² ρ` s.t. `∂_t ρ + ∇·(ρv) = 0`; convex in `(ρ, m=ρv)`. Papadakis, Peyré, Oudet, "Optimal transport with proximal splitting", *SIIMS* 7(1) 2014, [arXiv:1304.5784](https://arxiv.org/abs/1304.5784): staggered space-time grid, Douglas-Rachford / Chambolle-Pock with a Poisson solve per iteration (FFT/DCT on grids, GPU-friendly). JKO scheme: Jordan, Kinderlehrer, Otto, *SIAM J. Math. Anal.* 29 (1998), [doi:10.1137/S0036141096303359](https://doi.org/10.1137/S0036141096303359); entropic JKO via Sinkhorn: Peyré, "Entropic approximation of Wasserstein gradient flows", *SIIMS* 8(4) 2015, [arXiv:1502.06216](https://arxiv.org/abs/1502.06216). Not MVP.

## I. OT on persistence diagrams

Kerber, Morozov, Nigmetov, "Geometry Helps to Compare Persistence Diagrams", *J. Exp. Algorithmics* 22 (2017), [arXiv:1606.03357](https://arxiv.org/abs/1606.03357) (Hera). `W_q` between diagrams = min over partial matchings, with unmatched points matched to their diagonal projection; Hera builds the bipartite graph (points of A ∪ projections of B) vs (points of B ∪ projections of A), runs Bertsekas' auction with ε-scaling, and replaces the linear bid scan with a k-d tree / weighted nearest-neighbour query so each bid is `O(log n)`; relative error δ (default 0.01) is set by the final ε. Bottleneck distance: Hopcroft-Karp with geometric neighbour queries. Approximation for W₁: Dey & Zhang, SEA 2021, [doi:10.4230/LIPIcs.SEA.2021.14](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SEA.2021.14).

Connections to the rest of the memo:
- PD matching is partial OT with a linear reservoir (§D): the diagonal is the reservoir node, price = distance to the diagonal. So the same NS/auction code solves it, and Hera's k-d-tree auction is the "auction with geometric pruning" wanted for §B.5.
- Entropic version: Lacombe, Cuturi, Oudot, "Large scale computation of means and clusters for persistence diagrams using optimal transport", NeurIPS 2018, [arXiv:1805.08331](https://arxiv.org/abs/1805.08331): augment each diagram with the diagonal mass, discretise on a grid, run Sinkhorn with convolutions (§E); barycenters and k-means of thousands of diagrams on GPU. This is a direct unbalanced-Sinkhorn use case for the GPU kernel: cost `c(p, q) = ‖p−q‖_∞^q` (or `ℓ_2`), plus reservoir rows/columns with cost `dist(p, Δ)^q`.
- Fréchet means: Turner, Mileyko, Mukherjee, Harer, "Fréchet means for distributions of persistence diagrams", *DCG* 52 (2014) 44-70, [arXiv:1206.2790](https://arxiv.org/abs/1206.2790): alternate matching (Hera) and arithmetic mean of matched points (points matched to the diagonal are averaged with their projections); converges to a local minimum, the PD analogue of Cuturi-Doucet Algorithm 2 (§E).

## J. Numerical precision

- f32 floor for Sinkhorn. With potentials `|f|,|g| ~ ‖C‖∞`, the argument `(f_i + g_j − C_ij)/ε` carries absolute error ≈ `3·‖C‖∞·2^{−24} / ε`. For 1 % relative accuracy in plan entries this needs `ε ≳ 2·10⁻⁵ ‖C‖∞`; practically `ε/‖C‖∞ ≥ 10⁻⁴` in f32, i.e. with `C = |x−y|²` normalised to `diam = 1`, `blur = ε^{1/2} ≥ 10⁻²`. In f64 the arithmetic floor is `~10⁻¹²`; the iteration count becomes the limit long before. Always centre and scale coordinates to the unit box before uploading (also fixes the dot-product cancellation of §A.5).
- LSE. `LSE(z) = m + log Σ exp(z − m)`, `m = max z`. Tree reductions are pairwise summations (good). For zero weights (`log b_j = −∞`) do not rely on `−inf` arithmetic on GPU (next bullet): mask with `select()` and skip.
- WGSL finite-math. The WGSL spec lets implementations assume that overflow, infinities and NaN do not occur at runtime; such evaluations yield an indeterminate value, and `isInf/isNan` were removed; see gpuweb issues [#5109](https://github.com/gpuweb/gpuweb/issues/5109), [#2776](https://github.com/gpuweb/gpuweb/issues/2776), [#2270](https://github.com/gpuweb/gpuweb/issues/2270) and the tfjs experience [#7162](https://github.com/tensorflow/tfjs/issues/7162). Consequences: clamp LSE arguments (e.g. `max(z − m, −80)` before `exp`), initialise running maxima to `−1e30` not `−inf`, never test for NaN in shaders, and validate on CPU.
- f16. Range 6·10⁻⁵ to 65504, 11-bit mantissa: unusable for potentials or costs; at most for storing `exp(z − m) ∈ (0,1]` tiles with f32 accumulation. Not worth it for the MVP; FastSinkhorn lists "f16 kernel, f32 LSE accumulation" as future work ([arXiv:2605.00837](https://arxiv.org/html/2605.00837)).
- Choosing ε. Think in length: `ε = blur^p`, blur = fraction of the diameter you are willing to blur (0.01 to 0.05 typical for graphics; 0.1 for ML losses). Use ε-scaling from `diam^p`. Report `ε/‖C‖∞` in logs.
- When Sinkhorn is the wrong tool. You need a sparse/permutation plan (matching, registration with hard correspondences), the true `W_p` value to > 3 digits, ε below the f32 floor, or the cost has near-ties whose resolution matters (entropic plans split them). Then: NS/auction on CPU (§B), or IPOT/PDOT on GPU, or exact 1-D/sliced (§F). Symptoms: iteration count exploding as ε↓, marginal residual plateauing at ~`ulp(‖C‖∞)/ε`.
- Exact solvers. NS and Newton (semi-discrete) should run in f64 on CPU (wasm has f64 and `f64x2` SIMD); NS reduced-cost tests need a tolerance ≈ `1e−12·‖C‖∞`, or integerised costs. Auction: integer costs.
- Certificates. For NS/auction verify dual feasibility (`f_i + g_j ≤ C_ij` on all arcs) and complementary slackness; for Sinkhorn verify both marginals; these are cheap self-tests that catch precision failures.

## WebGPU compute constraints (as of 2026)

Sources: MDN [GPUSupportedLimits](https://developer.mozilla.org/en-US/docs/Web/API/GPUSupportedLimits), Chrome [134 release notes (subgroups)](https://developer.chrome.com/blog/new-in-webgpu-134), [133 (subgroups-f16 deprecation)](https://developer.chrome.com/blog/new-in-webgpu-133), [web.dev on browser support](https://web.dev/blog/webgpu-supported-major-browsers), [gpuweb implementation status](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status), [webgpufundamentals compute basics](https://webgpufundamentals.org/webgpu/lessons/webgpu-compute-shaders.html).

- Availability. Chrome/Edge 113+ (2023); Firefox 141 (Windows, 2025) and 145 (macOS Apple Silicon); Safari 26 (macOS/iOS/iPadOS/visionOS 26, Sept 2025). Assume WebGPU everywhere but keep the Rust/wasm CPU path as the universal fallback.
- Default limits (guaranteed minimum; request more via `requiredLimits` up to `adapter.limits`): `maxComputeWorkgroupSizeX/Y = 256`, `Z = 64`; `maxComputeInvocationsPerWorkgroup = 256` (product of `@workgroup_size` ≤ 256); `maxComputeWorkgroupStorageSize = 16384 B` (= 4096 f32 of `var<workgroup>`); `maxComputeWorkgroupsPerDimension = 65535`; `maxStorageBufferBindingSize = 128 MiB`; `maxBufferSize = 256 MiB`; `maxStorageBuffersPerShaderStage = 8`; `maxBindGroups = 4`; `maxUniformBufferBindingSize = 64 KiB`; `minStorageBufferOffsetAlignment = 256`. Browsers report bucketed limits for anti-fingerprinting, so query at runtime. Implication: a dense f32 `n×m` matrix is ≤ 128 MiB → n=m ≤ 5792 by default (8192 at 256 MiB); a stored-kernel design is a dead end above ~5k, an on-the-fly design has no such limit.
- Numeric types. `f32`, `i32`, `u32`; `f16` only with the optional `shader-f16` feature (`enable f16;`); no f64 in WGSL. Atomics only on `atomic<u32>/atomic<i32>` (no float atomics → design gather-style kernels; if you must scatter, pack to fixed point). Finite-math assumption: §J.
- Subgroups. Shipped in Chrome 134 (Feb 2025) as the `subgroups` feature: `enable subgroups;`, built-ins `subgroup_invocation_id`, `subgroup_size`, functions `subgroupAdd/Mul/Max/Min/And/Or/Xor`, `subgroupBroadcast(First)`, `subgroupShuffle(Up/Down/Xor)`, `subgroupBallot`, `subgroupElect`, quad ops; `adapter.info.subgroupMinSize/MaxSize`. Subgroup width varies 4 to 128 across vendors (typically 32 on NVIDIA/Apple, 32/64 AMD, 8 to 32 Intel) and is not fixed per shader, so never hard-code 32; write a `workgroup`-shared-memory reduction fallback for adapters without the feature (still the case on some Firefox/Safari configurations; check `adapter.features` at runtime). `subgroups-f16` was folded into `shader-f16 + subgroups`.
- Execution model. No forward-progress or scheduling-order guarantees between workgroups (breaks decoupled-look-back scans unless carefully written); `workgroupBarrier()` must be in uniform control flow; no recursion; dispatch grid ≤ 65535 per dimension (use 2-D grids for > 65535 workgroups). Readback requires a copy to a `MAP_READ` buffer and an async `mapAsync` → do not read back every iteration; run k iterations per submit and read a small residual buffer. Use `timestamp-query` (optional feature) for profiling.

Recommended Sinkhorn iteration on WebGPU (on-the-fly kernel, log domain; the FlashSinkhorn/FastSinkhorn/KeOps pattern):
1. Buffers: `X (n×d)`, `Y (m×d)`, `log a (n)`, `log b (m)`, `f (n)`, `g (m)`, uniforms `{ε, n, m, d, ρ-damping, ω}`. Ping-pong not needed: the f-step reads only `g`, the g-step reads only `f`.
2. Row kernel: `@workgroup_size(256)`, one invocation per row `i` (register-resident `x_i`, running `(m_i, s_i)`); loop over column tiles of `T` entries: cooperatively load `y_j, g_j, log b_j` for the tile into `var<workgroup>` (`T·(d+2)·4 B ≤ 16 KiB` → T = 512 for d = 3, 1024 for d = 2), `workgroupBarrier()`, each invocation scans the tile computing `z = log b_j + (g_j − |x_i − y_j|²)/ε` and updating its online LSE, barrier, next tile. Write `f_i = −ε(m_i + log s_i)` (times the unbalanced damping, then overrelax `f ← (1−ω)f_old + ωf`). Arithmetic intensity: each tile element is `~d+6` flops per row with one shared-memory read: compute-bound, which is what you want; `n=m=10⁴` is `10⁸` exp evaluations per half-step, i.e. a few ms on an integrated GPU.
3. Alternative mapping when `m` is small or `n` is small: one subgroup per row with `subgroupMax` then `subgroupAdd` to finish the LSE (FastSinkhorn's warp-reduce pattern); pick at runtime based on `subgroupMinSize`.
4. Residual: the row kernel already produced `LSE_j` for the current `g`, so `‖P1 − a‖₁` is one extra 256-wide reduction into a 1-element buffer; read it back every 10 to 20 iterations.
5. Symmetric/debiased terms and barycenters: batch the independent problems along `workgroup_id.y`.
6. Stored-cost variant (`n·m ≤ ~3·10⁷` f32): identical kernel reading a `C` tile from a storage buffer instead of recomputing; it is memory-bound and gives no accuracy advantage, so only use it for non-geometric costs.
7. Separable grid costs (images): two 1-D soft-min passes (`O(N^{1.5})`) or two Gaussian-blur passes (`O(N)`, standard domain): the fastest possible barycenter/colour-transfer path.

## Recommended MVP set (ordered) with test oracles

| # | Algorithm | Where | Oracle / acceptance test |
|---|---|---|---|
| 1 | 1-D OT (sorting/quantiles) + sliced Wasserstein (§F) | Rust CPU; WebGPU batched sort | Closed forms: `W₂²` between two 1-D Gaussians `= (μ₁−μ₂)² + (σ₁−σ₂)²`; between uniforms; permutation-invariance and `SW(μ,μ)=0`; brute-force NS on n ≤ 50 for the 1-D value; POT `ot.sliced_wasserstein_distance` with the same projection matrix and seed. |
| 2 | Log-domain Sinkhorn with ε-scaling, overrelaxation, debiased divergence, on-the-fly cost (§A) | Rust f32/f64 SIMD; WGSL tiled kernel | (a) small n: `OT_ε → EMD` from oracle #3 as ε↓, error `O(ε log n)`; (b) `d`-dim Gaussians: entropic OT closed form (Janati, Muzellec, Peyré, Cuturi, NeurIPS 2020, [arXiv:2006.02572](https://arxiv.org/abs/2006.02572)) and Bures-Wasserstein `W₂²` for ε→0; (c) POT `ot.sinkhorn(method='sinkhorn_log')` / GeomLoss `SamplesLoss("sinkhorn", blur, scaling, debias)` to 10⁻⁵ relative; (d) invariants: `S_ε ≥ 0`, `S_ε(a,a) = 0`, symmetry, marginal residual ≤ tol, GPU vs CPU-f64 agreement within the §J bound. |
| 3 | Network simplex, f64, block pivot (§B.1) | Rust CPU (n·m ≤ 2·10⁷) | LP oracle: HiGHS / `scipy.optimize.linprog` on n,m ≤ 60; POT `ot.emd` / `ot.emd2` to 10⁻¹² on n ≤ 2000; assignment vs `scipy.optimize.linear_sum_assignment`; 1-D inputs vs oracle #1; self-certificate: dual feasibility + complementary slackness + integrality for uniform weights. |
| 4 | Unbalanced Sinkhorn (KL reach ρ) + unbalanced divergence (§D) | same kernels as #2 | ρ→∞ recovers #2; POT `ot.unbalanced.sinkhorn_unbalanced` / GeomLoss `reach`; unbalanced Gaussian closed form (same NeurIPS 2020 paper); mass `m(P)` monotone in ρ. |
| 5 | Persistence-diagram OT: Hera (existing) for exact; entropic PD-OT as unbalanced Sinkhorn with diagonal reservoir (§I) | Hera wasm; GPU kernel from #4 | Hera with δ→10⁻⁶ as the reference; GUDHI `wasserstein_distance` (POT-backed); Lacombe et al. formulation must converge to Hera as ε↓; Fréchet mean: objective decreases monotonically, agrees with Turner et al. on hand-made 2 to 3-diagram examples. |
| 6 | Fixed-support barycenters: IBP + debiased; separable soft-min / Gaussian blur on grids (§E) | WGSL blur/soft-min passes | 1-D: barycenter = quantile average (closed form); Gaussians: Agueh-Carlier fixed-point covariance; two-measure `λ=(½,½)` barycenter of two Diracs/translates = midpoint (McCann interpolant); POT `ot.bregman.barycenter` and `convolutional_barycenter2d` / `_debiased`. |
| 7 | Semi-discrete OT: Geogram regular triangulation + KMT damped Newton (§C) | Rust/wasm CPU (+ GPU rasterised masses optional) | Analytic: uniform square vs 2 or 4 symmetric Diracs (cells are bisectors/quadrants; ψ = 0); uniform vs weighted Diracs on a line (cell boundaries from mass equations); Geogram's own `OptimalTransportMap` / pysdot on the same input; check `μ(Lag_i) = ν_i` to 10⁻⁹ and quadratic convergence in the tail; compare with #2 at small ε using a fine quadrature of μ. |
| 8 | Gromov-Wasserstein: entropic proximal + FGW Frank-Wolfe (NS inside) (§G) | GPU (entropic) / CPU (FW) | Isometry invariance: `GW(X, RX + t) = 0` (rotations, reflections) on asymmetric clouds; POT `ot.gromov.gromov_wasserstein` / `entropic_gromov_wasserstein` / `fused_gromov_wasserstein` with identical init and ε; objective monotone under proximal steps; FGW with α=0 reduces to #3. |

Later (post-MVP, in this order): Acc-Sinkhorn/Anderson if convergence at small ε matters; IPOT or PDOT-style exact solver on GPU for n ≈ 10⁴; column-generation NS for exact 10⁴ on CPU; low-rank Sinkhorn/GW only if n ≫ 10⁵.

Reference implementations for oracles: POT ([pythonot.github.io](https://pythonot.github.io/), [GitHub](https://github.com/PythonOT/POT)), GeomLoss/KeOps, OTT-JAX, pysdot, Geogram, Hera, GUDHI ([wasserstein user manual](https://gudhi.inria.fr/python/latest/wasserstein_distance_user.html)).
