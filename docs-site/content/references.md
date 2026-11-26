---
title: References and licences
description: The papers each solver follows, the test oracles, and the licences of the package and of the code it contains.
---

The solvers are Rust written from the papers below, with the exceptions listed under [Licences](#licences).

## Entropic transport (Sinkhorn)

- Cuturi, M. (2013). [Sinkhorn distances: lightspeed computation of optimal transport](https://arxiv.org/abs/1306.0895). _NeurIPS 26_.
- Schmitzer, B. (2019). [Stabilized sparse scaling algorithms for entropy regularized transport problems](https://arxiv.org/abs/1610.06519). _SIAM J. Sci. Comput._ 41(3). Stabilised kernel, absorption, log-domain stabilisation and ε-scaling.
- Thibault, A., Chizat, L., Dossal, C., Papadakis, N. (2021). [Overrelaxed Sinkhorn–Knopp algorithm for regularized optimal transport](https://arxiv.org/abs/1711.01851). _Algorithms_ 14(5):143. Over-relaxation with a monotone safeguard.
- Lehmann, T., von Renesse, M.-K., Sambale, A., Uschmajew, A. (2021). [A note on overrelaxation in the Sinkhorn algorithm](https://arxiv.org/abs/2012.12562). _Optim. Lett._ 16. The choice of ω.
- Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A., Peyré, G. (2019). [Interpolating between optimal transport and MMD using Sinkhorn divergences](https://arxiv.org/abs/1810.08278). _AISTATS_. Symmetric fixed point, Sinkhorn divergence.
- Genevay, A., Peyré, G., Cuturi, M. (2018). [Learning generative models with Sinkhorn divergences](https://arxiv.org/abs/1706.00292). _AISTATS_. Debiased divergence.
- Kosowsky, J. J., Yuille, A. L. (1994). The invisible hand algorithm: solving the assignment problem with statistical physics. _Neural Networks_ 7(3). ε-annealing.

## Exact transport

- Jonker, R., Volgenant, A. (1987). [A shortest augmenting path algorithm for dense and sparse linear assignment problems](https://doi.org/10.1007/BF02278710). _Computing_ 38. Square equal-mass problems up to n = 512.
- Orlin, J. B. (1997). [A polynomial time primal network simplex algorithm for minimum cost flows](https://doi.org/10.1007/BF02614365). _Mathematical Programming_ 78.
- Kennington, J. L., Helgason, R. V. (1980). _Algorithms for Network Programming_. Wiley. Spanning-tree indices.
- Grigoriadis, M. D. (1986). An efficient implementation of the network simplex method. _Mathematical Programming Study_ 26. Block-search pivoting.
- Bonneel, N., van de Panne, M., Paris, S., Heidrich, W. (2011). [Displacement interpolation using Lagrangian mass transport](https://doi.org/10.1145/2070781.2024192). _ACM Trans. Graph._ 30(6). Network simplex for transport.
- Shewchuk, J. R. (1997). [Adaptive precision floating-point arithmetic and fast robust geometric predicates](https://doi.org/10.1007/PL00009321). _Discrete Comput. Geom._ 18. Exact signs of the certificate.

## Certificates

- Ahuja, R. K., Magnanti, T. L., Orlin, J. B. (1993). _Network Flows_. Prentice Hall, Ch. 9. Complementary slackness for minimum-cost flow.
- Knuth, D. E. (1997). _The Art of Computer Programming_ 2, 3rd ed., §4.2.2. Addison-Wesley. TwoSum, the error-free sum.

## One-dimensional and sliced transport

- Villani, C. (2003). _Topics in Optimal Transportation_. AMS, Graduate Studies in Mathematics 58. Theorem 2.18, the monotone coupling on the line.
- Rabin, J., Peyré, G., Delon, J., Bernot, M. (2011). [Wasserstein barycenter and its application to texture mixing](https://doi.org/10.1007/978-3-642-24785-9_37). _SSVM_, LNCS 6667.
- Bonneel, N., Rabin, J., Peyré, G., Pfister, H. (2015). [Sliced and Radon Wasserstein barycenters of measures](https://doi.org/10.1007/s10851-014-0506-3). _J. Math. Imaging Vis._ 51.

## Reproducible directions

- Blackman, D., Vigna, S. (2021). [Scrambled linear pseudorandom number generators](https://doi.org/10.1145/3460772). _ACM Trans. Math. Softw._ 47(4):36. xoshiro128**.
- Steele, G. L., Lea, D., Flood, C. H. (2014). [Fast splittable pseudorandom number generators](https://doi.org/10.1145/2660193.2660195). _OOPSLA_. Seeding.
- Marsaglia, G. (1972). Choosing a point from the surface of a sphere. _Ann. Math. Statist._ 43(2):645–646. d = 3.
- Marsaglia, G., Bray, T. A. (1964). A convenient method for generating normal variables. _SIAM Review_ 6(3):260–264. The polar method, d ≥ 4.
- Sun Microsystems (1993). fdlibm 5.3, `e_log.c`. The logarithm.

## Unbalanced transport

- Chizat, L., Peyré, G., Schmitzer, B., Vialard, F.-X. (2018). [Scaling algorithms for unbalanced optimal transport problems](https://arxiv.org/abs/1607.05816). _Math. Comp._ 87.
- Séjourné, T., Feydy, J., Vialard, F.-X., Trouvé, A., Peyré, G. (2019). [Sinkhorn divergences for unbalanced optimal transport](https://arxiv.org/abs/1910.12958). arXiv.

## Barycenters

- Benamou, J.-D., Carlier, G., Cuturi, M., Nenna, L., Peyré, G. (2015). [Iterative Bregman projections for regularized transportation problems](https://arxiv.org/abs/1412.5154). _SIAM J. Sci. Comput._ 37(2).
- Cuturi, M., Doucet, A. (2014). [Fast computation of Wasserstein barycenters](https://arxiv.org/abs/1310.4375). _ICML_.
- Janati, H., Cuturi, M., Gramfort, A. (2020). [Debiased Sinkhorn barycenters](https://arxiv.org/abs/2006.02575). _ICML_. Experimental here.

## Gromov–Wasserstein

- Mémoli, F. (2011). [Gromov–Wasserstein distances and the metric approach to object matching](https://doi.org/10.1007/s10208-011-9093-5). _Found. Comput. Math._ 11.
- Peyré, G., Cuturi, M., Solomon, J. (2016). Gromov–Wasserstein averaging of kernel and distance matrices. _ICML_, PMLR 48.

## Persistence diagrams

- Mileyko, Y., Mukherjee, S., Harer, J. (2011). [Probability measures on the space of persistence diagrams](https://doi.org/10.1088/0266-5611/27/12/124007). _Inverse Problems_ 27(12). `W_q` between diagrams.
- Edelsbrunner, H., Harer, J. (2010). _Computational Topology: An Introduction_. AMS. §VIII.2–4, the bottleneck distance and the diagonal in the matching.
- Efrat, A., Itai, A., Katz, M. J. (2001). [Geometry helps in bottleneck matching and related problems](https://doi.org/10.1007/s00453-001-0016-8). _Algorithmica_ 31(1).
- Kerber, M., Morozov, D., Nigmetov, A. (2017). [Geometry helps to compare persistence diagrams](https://arxiv.org/abs/1606.03357). _ACM J. Exp. Algorithmics_ 22.
- Mendelsohn, N. S., Dulmage, A. L. (1958). Some generalizations of the problem of distinct representatives. _Canad. J. Math._ 10.

## WebGPU kernels and shared numerics

- Charlier, B., Feydy, J., Glaunès, J., Collin, F.-D., Durif, G. (2021). [Kernel operations on the GPU, with autodiff, without memory overflows](https://arxiv.org/abs/2004.11127). _J. Mach. Learn. Res._ 22. Online log-sum-exp reduction.
- Ye, F. X.-F., Li, X., Yu, A., Chang, M.-C., Chu, L., Wertheimer, D. (2026). [FlashSinkhorn: IO-aware entropic optimal transport on GPU](https://arxiv.org/abs/2602.03067). arXiv. Tiled log-domain Sinkhorn on GPUs.
- Goto, K., van de Geijn, R. A. (2008). Anatomy of high-performance matrix multiplication. _ACM Trans. Math. Softw._ 34(3). Register tiles.
- Cody, W. J., Waite, W. (1980). _Software Manual for the Elementary Functions_. Prentice-Hall. Argument reduction of `exp`.
- Muller, J.-M. (2016). _Elementary Functions: Algorithms and Implementation_, 3rd ed. Birkhäuser. Polynomial approximation of `exp`.

## General reference

- Peyré, G., Cuturi, M. (2019). [Computational optimal transport](https://arxiv.org/abs/1803.00567). _Foundations and Trends in Machine Learning_ 11(5–6).

## Test oracles

Used in the package's tests:

- Flamary, R. et al. (2021). [POT: Python Optimal Transport](https://pythonot.github.io/). _J. Mach. Learn. Res._ 22(78). MIT.
- Virtanen, P. et al. (2020). SciPy 1.0. _Nature Methods_ 17. BSD-3-Clause. `linear_sum_assignment`, HiGHS `linprog`, `cdist`.
- Maria, C., Boissonnat, J.-D., Glisse, M., Yvinec, M. (2014). The Gudhi library: simplicial complexes and persistent homology. _ICMS_, LNCS 8592. MIT.
- Hera (Kerber, Morozov and Nigmetov 2017), through GUDHI. BSD-3-Clause.
- networkx. BSD-3-Clause. Exact min-cost-flow optima.

## Licences

`@topolab/ot` is MIT licensed, Copyright (c) 2026 topolab. The compiled package contains code derived from four third-party sources, each under its own terms:

- **LEMON 1.3.1** (Boost Software License 1.0). The network simplex pivot of `emd` (block search, leaving arc, flow, tree and potential updates) is derived from LEMON's `NetworkSimplex` in `lemon/network_simplex.h`. The derived parts of `emd.rs` carry LEMON's copyright notice and the Boost Software License 1.0. The Rust crate `ot-core` is licensed `MIT AND BSL-1.0 AND SunPro`.
- **fdlibm 5.3** (Sun Microsystems' notice). The logarithm that `randomDirections` uses is a translation of `e_log.c`.
- **musl and Arm Limited's optimized-routines** (MIT). The `exp`, `log`, `pow` and `hypot` of the `musl-math` crate, ported from musl 1.2's `src/math` (the libm Emscripten links); `diagramWasserstein` uses its `pow`.
- **The Rust standard library's `libm`** (MIT; Sun Microsystems' notices). The `exp`, `expm1`, `log` and `pow` that the other solvers reach through `f64::exp`, `f64::exp_m1`, `f64::ln` and `f64::powf` are FreeBSD's versions of fdlibm's `e_exp.c`, `s_expm1.c`, `e_log.c` and `e_pow.c`.

The wasm also contains the rest of the Rust standard library (Apache-2.0 OR MIT; `compiler_builtins`, MIT AND Apache-2.0 WITH LLVM-exception), its allocator and hash tables (MIT OR Apache-2.0), and the crates under `wasm-bindgen` (MIT OR Apache-2.0); the JavaScript glue is generated by wasm-bindgen. The full notices and licence texts are in the package's `THIRD_PARTY_LICENSES.md`, which ships in `node_modules/@topolab/ot/`, and at [topolab.ai/licenses/](https://topolab.ai/licenses/).
