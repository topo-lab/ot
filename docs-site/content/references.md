---
title: References
description: The papers each solver follows, numbered as the documentation cites them, and the test oracles.
tableOfContents:
  maxHeadingLevel: 2
---

The solvers are Rust written from the papers below, with the exceptions listed under [Licences](/licences/). The documentation cites these sources by number: [n] in a page links to the entry here, and each entry lists the pages that cite it.

## Entropic transport (Sinkhorn)

### Cuturi 2013

Cuturi, M. (2013). [Sinkhorn distances: lightspeed computation of optimal transport](https://arxiv.org/abs/1306.0895). _NeurIPS 26_.

### Schmitzer 2019

Schmitzer, B. (2019). [Stabilized sparse scaling algorithms for entropy regularized transport problems](https://arxiv.org/abs/1610.06519). _SIAM J. Sci. Comput._ 41(3).

### Thibault et al. 2021

Thibault, A., Chizat, L., Dossal, C., Papadakis, N. (2021). [Overrelaxed Sinkhorn–Knopp algorithm for regularized optimal transport](https://arxiv.org/abs/1711.01851). _Algorithms_ 14(5):143.

### Lehmann et al. 2021

Lehmann, T., von Renesse, M.-K., Sambale, A., Uschmajew, A. (2021). [A note on overrelaxation in the Sinkhorn algorithm](https://arxiv.org/abs/2012.12562). _Optim. Lett._ 16.

### Feydy et al. 2019

Feydy, J., Séjourné, T., Vialard, F.-X., Amari, S., Trouvé, A., Peyré, G. (2019). [Interpolating between optimal transport and MMD using Sinkhorn divergences](https://arxiv.org/abs/1810.08278). _AISTATS_.

### Genevay, Peyré and Cuturi 2018

Genevay, A., Peyré, G., Cuturi, M. (2018). [Learning generative models with Sinkhorn divergences](https://arxiv.org/abs/1706.00292). _AISTATS_.

### Kosowsky and Yuille 1994

Kosowsky, J. J., Yuille, A. L. (1994). The invisible hand algorithm: solving the assignment problem with statistical physics. _Neural Networks_ 7(3).

## Exact transport

### Jonker and Volgenant 1987

Jonker, R., Volgenant, A. (1987). [A shortest augmenting path algorithm for dense and sparse linear assignment problems](https://doi.org/10.1007/BF02278710). _Computing_ 38.

### Orlin 1997

Orlin, J. B. (1997). [A polynomial time primal network simplex algorithm for minimum cost flows](https://doi.org/10.1007/BF02614365). _Mathematical Programming_ 78.

### Kennington and Helgason 1980

Kennington, J. L., Helgason, R. V. (1980). _Algorithms for Network Programming_. Wiley.

### Grigoriadis 1986

Grigoriadis, M. D. (1986). An efficient implementation of the network simplex method. _Mathematical Programming Study_ 26.

### Bonneel et al. 2011

Bonneel, N., van de Panne, M., Paris, S., Heidrich, W. (2011). [Displacement interpolation using Lagrangian mass transport](https://doi.org/10.1145/2070781.2024192). _ACM Trans. Graph._ 30(6).

### Shewchuk 1997

Shewchuk, J. R. (1997). [Adaptive precision floating-point arithmetic and fast robust geometric predicates](https://doi.org/10.1007/PL00009321). _Discrete Comput. Geom._ 18.

## Certificates

### Ahuja, Magnanti and Orlin 1993

Ahuja, R. K., Magnanti, T. L., Orlin, J. B. (1993). _Network Flows_. Prentice Hall.

### Knuth 1997

Knuth, D. E. (1997). _The Art of Computer Programming_ 2, 3rd ed. Addison-Wesley.

## One-dimensional and sliced transport

### Villani 2003

Villani, C. (2003). _Topics in Optimal Transportation_. AMS, Graduate Studies in Mathematics 58.

### Rabin et al. 2011

Rabin, J., Peyré, G., Delon, J., Bernot, M. (2011). [Wasserstein barycenter and its application to texture mixing](https://doi.org/10.1007/978-3-642-24785-9_37). _SSVM_, LNCS 6667.

### Bonneel et al. 2015

Bonneel, N., Rabin, J., Peyré, G., Pfister, H. (2015). [Sliced and Radon Wasserstein barycenters of measures](https://doi.org/10.1007/s10851-014-0506-3). _J. Math. Imaging Vis._ 51.

## Reproducible directions

### Blackman and Vigna 2021

Blackman, D., Vigna, S. (2021). [Scrambled linear pseudorandom number generators](https://doi.org/10.1145/3460772). _ACM Trans. Math. Softw._ 47(4):36.

### Steele, Lea and Flood 2014

Steele, G. L., Lea, D., Flood, C. H. (2014). [Fast splittable pseudorandom number generators](https://doi.org/10.1145/2660193.2660195). _OOPSLA_.

### Marsaglia 1972

Marsaglia, G. (1972). Choosing a point from the surface of a sphere. _Ann. Math. Statist._ 43(2):645–646.

### Marsaglia and Bray 1964

Marsaglia, G., Bray, T. A. (1964). A convenient method for generating normal variables. _SIAM Review_ 6(3):260–264.

### Sun Microsystems 1993

Sun Microsystems (1993). fdlibm 5.3, `e_log.c`.

## Unbalanced transport

### Chizat et al. 2018

Chizat, L., Peyré, G., Schmitzer, B., Vialard, F.-X. (2018). [Scaling algorithms for unbalanced optimal transport problems](https://arxiv.org/abs/1607.05816). _Math. Comp._ 87.

### Séjourné et al. 2019

Séjourné, T., Feydy, J., Vialard, F.-X., Trouvé, A., Peyré, G. (2019). [Sinkhorn divergences for unbalanced optimal transport](https://arxiv.org/abs/1910.12958). arXiv.

## Barycenters

### Benamou et al. 2015

Benamou, J.-D., Carlier, G., Cuturi, M., Nenna, L., Peyré, G. (2015). [Iterative Bregman projections for regularized transportation problems](https://arxiv.org/abs/1412.5154). _SIAM J. Sci. Comput._ 37(2).

### Cuturi and Doucet 2014

Cuturi, M., Doucet, A. (2014). [Fast computation of Wasserstein barycenters](https://arxiv.org/abs/1310.4375). _ICML_.

### Janati, Cuturi and Gramfort 2020

Janati, H., Cuturi, M., Gramfort, A. (2020). [Debiased Sinkhorn barycenters](https://arxiv.org/abs/2006.02575). _ICML_.

## Gromov–Wasserstein

### Mémoli 2011

Mémoli, F. (2011). [Gromov–Wasserstein distances and the metric approach to object matching](https://doi.org/10.1007/s10208-011-9093-5). _Found. Comput. Math._ 11.

### Peyré, Cuturi and Solomon 2016

Peyré, G., Cuturi, M., Solomon, J. (2016). Gromov–Wasserstein averaging of kernel and distance matrices. _ICML_, PMLR 48.

## Persistence diagrams

### Mileyko, Mukherjee and Harer 2011

Mileyko, Y., Mukherjee, S., Harer, J. (2011). [Probability measures on the space of persistence diagrams](https://doi.org/10.1088/0266-5611/27/12/124007). _Inverse Problems_ 27(12).

### Edelsbrunner and Harer 2010

Edelsbrunner, H., Harer, J. (2010). _Computational Topology: An Introduction_. AMS.

### Efrat, Itai and Katz 2001

Efrat, A., Itai, A., Katz, M. J. (2001). [Geometry helps in bottleneck matching and related problems](https://doi.org/10.1007/s00453-001-0016-8). _Algorithmica_ 31(1).

### Kerber, Morozov and Nigmetov 2017

Kerber, M., Morozov, D., Nigmetov, A. (2017). [Geometry helps to compare persistence diagrams](https://arxiv.org/abs/1606.03357). _ACM J. Exp. Algorithmics_ 22.

### Mendelsohn and Dulmage 1958

Mendelsohn, N. S., Dulmage, A. L. (1958). Some generalizations of the problem of distinct representatives. _Canad. J. Math._ 10.

## WebGPU kernels and shared numerics

### Charlier et al. 2021

Charlier, B., Feydy, J., Glaunès, J., Collin, F.-D., Durif, G. (2021). [Kernel operations on the GPU, with autodiff, without memory overflows](https://arxiv.org/abs/2004.11127). _J. Mach. Learn. Res._ 22.

### Ye et al. 2026

Ye, F. X.-F., Li, X., Yu, A., Chang, M.-C., Chu, L., Wertheimer, D. (2026). [FlashSinkhorn: IO-aware entropic optimal transport on GPU](https://arxiv.org/abs/2602.03067). arXiv.

### Goto and van de Geijn 2008

Goto, K., van de Geijn, R. A. (2008). Anatomy of high-performance matrix multiplication. _ACM Trans. Math. Softw._ 34(3).

### Cody and Waite 1980

Cody, W. J., Waite, W. (1980). _Software Manual for the Elementary Functions_. Prentice-Hall.

### Muller 2016

Muller, J.-M. (2016). _Elementary Functions: Algorithms and Implementation_, 3rd ed. Birkhäuser.

## General reference

### Peyré and Cuturi 2019

Peyré, G., Cuturi, M. (2019). [Computational optimal transport](https://arxiv.org/abs/1803.00567). _Foundations and Trends in Machine Learning_ 11(5–6).

## Test oracles

- Flamary, R. et al. (2021). [POT: Python Optimal Transport](https://pythonot.github.io/). _J. Mach. Learn. Res._ 22(78). MIT.
- Virtanen, P. et al. (2020). SciPy 1.0. _Nature Methods_ 17. BSD-3-Clause.
- Maria, C., Boissonnat, J.-D., Glisse, M., Yvinec, M. (2014). The Gudhi library: simplicial complexes and persistent homology. _ICMS_, LNCS 8592. MIT.
- Hera ([Kerber, Morozov and Nigmetov 2017](#kerber-morozov-and-nigmetov-2017)). BSD-3-Clause.
- networkx. BSD-3-Clause.
