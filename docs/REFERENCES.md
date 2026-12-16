# References

The solvers in `crates/ot-core` are Rust written from the papers below. The
shipped WebAssembly contains code derived from four other sources: the network
simplex pivot in `emd.rs`, from LEMON 1.3.1's `NetworkSimplex` (Boost Software
License 1.0); the logarithm in `fdlibm.rs`, from fdlibm's `e_log.c` (Sun
Microsystems); `crates/musl-math`, from musl's `exp`, `log`, `pow` and `hypot`
(MIT); and the `exp`, `expm1`, `log` and `pow` of the Rust standard library's
`libm` (MIT; FreeBSD's versions of Sun Microsystems' fdlibm routines), which
`f64::exp`, `f64::exp_m1`, `f64::ln` and `f64::powf` compile to. Besides that,
it contains the rest of the Rust standard library and the wasm-bindgen glue.
The notices and licence texts are in `THIRD_PARTY_LICENSES.md`.

## Algorithms, by module

### `sinkhorn.rs` — entropic optimal transport
- Cuturi, M. (2013). Sinkhorn distances: lightspeed computation of optimal transport. *NeurIPS 26*. arXiv:1306.0895.
- Schmitzer, B. (2019). Stabilized sparse scaling algorithms for entropy regularized transport problems. *SIAM J. Sci. Comput.* 41(3). arXiv:1610.06519. (log-domain stabilisation, ε-scaling)
- Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A., Peyré, G. (2019). Interpolating between optimal transport and MMD using Sinkhorn divergences. *AISTATS*. arXiv:1810.08278. (symmetric fixed point, Sinkhorn divergence)
- Genevay, A., Peyré, G., Cuturi, M. (2018). Learning generative models with Sinkhorn divergences. *AISTATS*. arXiv:1706.00292. (debiased divergence)
- Kosowsky, J. J., Yuille, A. L. (1994). The invisible hand algorithm: solving the assignment problem with statistical physics. *Neural Networks* 7(3). (ε-annealing)

### `kernel.rs`, `fastmath.rs`, `linalg.rs` — shared numerics
- Schmitzer, B. (2019), as above: stabilised kernel `K̂ = exp((f̂ + ĝ − C)/ε)`, absorption of the scalings into the log potentials (§3.1, Alg. 2).
- Cody, W. J., Waite, W. (1980). *Software Manual for the Elementary Functions*. Prentice-Hall. (argument reduction `x = k ln2 + r` with a split `ln 2`)
- Muller, J.-M. (2016). *Elementary Functions: Algorithms and Implementation*, 3rd ed. Birkhäuser. (polynomial approximation of `e^r` on `|r| ≤ ln2/2`; the coefficients here are our own mpmath Chebyshev fit)
- Goto, K., van de Geijn, R. A. (2008). Anatomy of high-performance matrix multiplication. *ACM Trans. Math. Softw.* 34(3). (register tile with a packed panel of `B`)

### `emd.rs` — exact optimal transport by network simplex
- Orlin, J. B. (1997). A polynomial time primal network simplex algorithm for minimum cost flows. *Mathematical Programming* 78. doi:10.1007/BF02614365.
- Kennington, J. L., Helgason, R. V. (1980). *Algorithms for Network Programming*. Wiley. (spanning-tree indices: parent, thread, reverse thread)
- Grigoriadis, M. D. (1986). An efficient implementation of the network simplex method. *Mathematical Programming Study* 26. (block-search pivoting)
- Bonneel, N., van de Panne, M., Paris, S., Heidrich, W. (2011). Displacement interpolation using Lagrangian mass transport. *ACM Trans. Graph.* 30(6), SIGGRAPH Asia. doi:10.1145/2070781.2024192. (network simplex for OT; also displacement interpolation)
- Dezső, B., Jüttner, A., Kovács, P. (2011). LEMON – an open source C++ graph template library. *Electron. Notes Theor. Comput. Sci.* 264(5). doi:10.1016/j.entcs.2011.06.003. The pivot code (block search, leaving arc, flow, tree and potential updates) is derived from LEMON 1.3.1, `lemon/network_simplex.h` (Boost Software License 1.0); see `THIRD_PARTY_LICENSES.md`.

### `emd/assignment.rs` — square problems with equal masses
- Jonker, R., Volgenant, A. (1987). A shortest augmenting path algorithm for dense and sparse linear assignment problems. *Computing* 38. doi:10.1007/BF02278710. (column reduction, Dijkstra augmentation; the paper's reduction transfer and augmenting row reduction are left out, measured in the module docs)
- Shewchuk, J. R. (1997). Adaptive precision floating-point arithmetic and fast robust geometric predicates. *Discrete Comput. Geom.* 18. doi:10.1007/PL00009321. (Grow-Expansion, for the exact signs of the certificate)
- Knuth, D. E. (1997). *The Art of Computer Programming* 2, 3rd ed., §4.2.2. Addison-Wesley. (TwoSum, the error-free sum)

### `one_d.rs` — one-dimensional and sliced transport
- Villani, C. (2003). *Topics in Optimal Transportation*. AMS, Graduate Studies in Mathematics 58. Theorem 2.18 (monotone coupling on the line).
- Rabin, J., Peyré, G., Delon, J., Bernot, M. (2011). Wasserstein barycenter and its application to texture mixing. *SSVM*, LNCS 6667. doi:10.1007/978-3-642-24785-9_37.
- Bonneel, N., Rabin, J., Peyré, G., Pfister, H. (2015). Sliced and Radon Wasserstein barycenters of measures. *J. Math. Imaging Vis.* 51. doi:10.1007/s10851-014-0506-3.

### `directions.rs` — reproducible unit directions (`randomDirections`)
- Blackman, D., Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM Trans. Math. Softw.* 47(4):36. doi:10.1145/3460772. (xoshiro128**)
- Steele, G. L., Lea, D., Flood, C. H. (2014). Fast splittable pseudorandom number generators. *OOPSLA*. doi:10.1145/2660193.2660195. (SplitMix, here with the 32-bit MurmurHash3 finaliser, for seeding)
- Marsaglia, G. (1972). Choosing a point from the surface of a sphere. *Ann. Math. Statist.* 43(2):645–646. (d = 3)
- Marsaglia, G., Bray, T. A. (1964). A convenient method for generating normal variables. *SIAM Review* 6(3):260–264. (the polar method, d ≥ 4)
- Sun Microsystems (1993). fdlibm 5.3, `e_log.c`. (`fdlibm.rs`, a translation; notice in `THIRD_PARTY_LICENSES.md`)

### `certificate.rs` — the LP-duality certificate (`emdVerify`)
- Knuth (1997), §4.2.2, as above. (TwoSum for the reduced costs)
- Ahuja, R. K., Magnanti, T. L., Orlin, J. B. (1993). *Network Flows*. Prentice Hall, Ch. 9. (complementary slackness for minimum-cost flow)

### `unbalanced.rs` — unbalanced entropic transport
- Chizat, L., Peyré, G., Schmitzer, B., Vialard, F.-X. (2018). Scaling algorithms for unbalanced optimal transport problems. *Math. Comp.* 87. arXiv:1607.05816.
- Séjourné, T., Feydy, J., Vialard, F.-X., Trouvé, A., Peyré, G. (2019). Sinkhorn divergences for unbalanced optimal transport. arXiv:1910.12958.

### `barycenter.rs` — fixed-support entropic barycenters
- Benamou, J.-D., Carlier, G., Cuturi, M., Nenna, L., Peyré, G. (2015). Iterative Bregman projections for regularized transportation problems. *SIAM J. Sci. Comput.* 37(2). arXiv:1412.5154.
- Cuturi, M., Doucet, A. (2014). Fast computation of Wasserstein barycenters. *ICML*. arXiv:1310.4375.
- Janati, H., Cuturi, M., Gramfort, A. (2020). Debiased Sinkhorn barycenters. *ICML*. arXiv:2006.02575. (experimental here; see the module notes)

### `gromov.rs` — entropic Gromov–Wasserstein
- Mémoli, F. (2011). Gromov–Wasserstein distances and the metric approach to object matching. *Found. Comput. Math.* 11. doi:10.1007/s10208-011-9093-5.
- Peyré, G., Cuturi, M., Solomon, J. (2016). Gromov–Wasserstein averaging of kernel and distance matrices. *ICML*, PMLR 48.

### `persistence.rs` — distances between persistence diagrams
- Mileyko, Y., Mukherjee, S., Harer, J. (2011). Probability measures on the space of persistence diagrams. *Inverse Problems* 27(12). doi:10.1088/0266-5611/27/12/124007. (`W_q` between diagrams)
- Edelsbrunner, H., Harer, J. (2010). *Computational Topology: An Introduction*. AMS. §VIII.2–4 (bottleneck distance, the diagonal in the matching).
- Efrat, A., Itai, A., Katz, M. J. (2001). Geometry helps in bottleneck matching and related problems. *Algorithmica* 31(1). doi:10.1007/s00453-001-0016-8. (threshold matching with a geometric neighbour oracle, candidate values)
- Kerber, M., Morozov, D., Nigmetov, A. (2017). Geometry helps to compare persistence diagrams. *ACM J. Exp. Algorithmics* 22. arXiv:1606.03357. (diagonal reduction, k-d tree with deletions, exact search after bisection)
- Mendelsohn, N. S., Dulmage, A. L. (1958). Some generalizations of the problem of distinct representatives. *Canad. J. Math.* 10. (a matching covering the far points of both sides exists iff each side's far points can be covered)
- Villani (2003), Thm 2.18, as above (sorted matching of the essential points).

### `gpu/sinkhorn.wgsl` — WebGPU kernel
- Charlier, B., Feydy, J., Glaunès, J., Collin, F.-D., Durif, G. (2021). Kernel operations on the GPU, with autodiff, without memory overflows. *J. Mach. Learn. Res.* 22. arXiv:2004.11127. (online log-sum-exp reduction pattern)
- FlashSinkhorn [37](https://topolab.ai/ot/docs/references/#ye-et-al-2026). Tiled log-domain Sinkhorn on GPUs.

### Interpolation shown in the demo
- McCann, R. J. (1997). A convexity principle for interacting gases. *Adv. Math.* 128(1). (displacement interpolation)

## General reference
- Peyré, G., Cuturi, M. (2019). Computational optimal transport. *Foundations and Trends in Machine Learning* 11(5–6). arXiv:1803.00567.

## Test oracles
- Flamary, R. et al. (2021). POT: Python Optimal Transport. *J. Mach. Learn. Res.* 22(78). MIT licence. https://pythonot.github.io/
- Virtanen, P. et al. (2020). SciPy 1.0. *Nature Methods* 17. BSD-3-Clause. (`linear_sum_assignment`, HiGHS via `linprog`)
- Maria, C., Boissonnat, J.-D., Glisse, M., Yvinec, M. (2014). The Gudhi library: simplicial complexes and persistent homology. *ICMS*, LNCS 8592. MIT licence. (`gudhi.wasserstein.wasserstein_distance`, `gudhi.bottleneck_distance` as oracles)
- Kerber, Morozov, Nigmetov (2017), as above: Hera, BSD-3-Clause, called through GUDHI (`gudhi.hera.bottleneck_distance(delta=0)`) as an oracle.
- Crouse, D. F. (2016). On implementing 2D rectangular assignment algorithms. *IEEE Trans. Aerosp. Electron. Syst.* 52(4). (SciPy's assignment solver)
