//! # topolab-ot
//!
//! Optimal transport (OT) solvers with no dependencies outside topolab, written from
//! the primary papers; the network simplex pivot in [`emd`] is derived from
//! LEMON (see its module documentation and `THIRD_PARTY_LICENSES.md`), the
//! logarithm of [`directions`] is fdlibm's (Sun Microsystems, notice in
//! `THIRD_PARTY_LICENSES.md`), and [`persistence`] takes its powers from
//! the `pow` of `topolab-musl-math` (a port of musl's `pow`, MIT), so that its
//! distances have the bits of @topolab/tda's on every target. Everything here
//! compiles to `wasm32-unknown-unknown` with no platform dependencies and is
//! the CPU reference for the WebGPU kernels in the `@topolab/ot` npm package.
//!
//! All matrices are dense, row-major `f64` slices. A cost matrix between `n`
//! source points and `m` target points has length `n * m` with `C[i*m + j]`.
//!
//! | Module         | Problem                                   | Primary reference                              |
//! |----------------|-------------------------------------------|------------------------------------------------|
//! | [`cost`]       | pairwise cost matrices                    | —                                              |
//! | [`sinkhorn`]   | entropic OT, stabilised kernel scaling, ε-scaling, S_ε | Cuturi 2013; Schmitzer 2019; Feydy et al. 2019 |
//! | [`emd`]        | exact OT (transportation LP)              | Orlin 1997 network simplex; Bonneel et al. 2011|
//! | [`one_d`]      | 1-D closed form, sliced Wasserstein       | Villani 2003 §2.2; Bonneel et al. 2015          |
//! | [`unbalanced`] | KL-penalised unbalanced entropic OT       | Chizat, Peyré, Schmitzer, Vialard 2018         |
//! | [`barycenter`] | fixed-support entropic barycenters (IBP; debiased: experimental) | Benamou, Carlier, Cuturi, Nenna, Peyré 2015    |
//! | [`gromov`]     | entropic Gromov–Wasserstein (experimental) | Peyré, Cuturi, Solomon 2016                    |
//! | [`linalg`]     | f32 matrix product (register-tiled)        | —                                              |
//! | [`certificate`]| LP-duality certificate of an exact OT result | —                                            |
//! | [`directions`] | reproducible unit directions (sliced projections) | Blackman & Vigna 2021; Marsaglia 1972; Marsaglia & Bray 1964 |
//! | [`persistence`]| exact `W_q` and bottleneck between persistence diagrams | Mileyko et al. 2011; Efrat, Itai, Katz 2001; Kerber, Morozov, Nigmetov 2017 |
//!
//! The tests compare the solvers with POT (MIT), SciPy, GUDHI and Hera, among
//! other references.

// Only the AArch64 assignment intrinsics opt out of this lint.
#![deny(unsafe_code)]
#![warn(missing_docs)]
// Index loops over row-major slices are deliberate (they read like the
// papers' formulas and autovectorise); `!(x >= 0.0)` is the intended NaN trap.
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]

pub mod barycenter;
pub mod certificate;
pub mod cost;
pub mod directions;
pub mod emd;
pub mod error;
pub(crate) mod fastmath;
pub(crate) mod fdlibm;
pub mod gromov;
pub(crate) mod kernel;
pub mod linalg;
pub mod one_d;
pub mod persistence;
pub(crate) mod relax;
pub mod sinkhorn;
pub(crate) mod spell;
pub mod unbalanced;
pub(crate) mod util;

pub use error::OtError;
pub use kernel::check_reg;
pub use util::matrix_len;

/// The README's examples, run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
