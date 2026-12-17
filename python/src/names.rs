//! Parameter names: `topolab-ot` names parameters as its Rust code does
//! (`cost`, `dgm1`); each function here carries the Python package's names
//! for them, as the wasm bindings carry the npm package's
//! (`crates/ot-wasm/src/api.rs`). The Python names are the npm names in
//! snake_case.

/// Parameter names of one function: `(the engine's name, the Python package's)`.
pub type Names = &'static [(&'static str, &'static str)];

/// Names every function translates the same way (after its own).
pub const COMMON: Names = &[];
/// No names of its own.
pub const SAME: Names = &[];
/// `pairwise_cost(x, y)`: the engine's `x` and `y` are the clouds' coordinates.
pub const PAIRWISE: Names = &[];
/// Functions with one cost matrix, `M`.
pub const TRANSPORT: Names = &[("cost", "M")];
/// `sinkhorn_unbalanced`.
pub const UNBALANCED: Names = &[("cost", "M")];
/// `sinkhorn_divergence`, solve between `a` and `b`.
pub const DIVERGENCE_XY: Names = &[("cost", "MXY")];
/// `sinkhorn_divergence`, solve of `a` with itself.
pub const DIVERGENCE_XX: Names = &[("cost", "MXX")];
/// `sinkhorn_divergence`, solve of `b` with itself (the engine calls its one
/// weight vector `a`).
pub const DIVERGENCE_YY: Names = &[("cost", "MYY"), ("a", "b")];
/// `entropic_gromov_wasserstein(C1, C2, a, b)`: the engine calls the weights `p`, `q`.
pub const GROMOV: Names = &[
    ("d1", "C1"),
    ("d2", "C2"),
    ("p", "a"),
    ("q", "b"),
    (
        "the marginal error of initial_plan",
        "the marginal error of initial_plan",
    ),
];
/// `diagram_wasserstein(D, E)` and `diagram_bottleneck(D, E)`.
pub const DIAGRAMS: Names = &[("dgm1", "D"), ("dgm2", "E")];

/// npm function names the engine's messages use, and this package's.
const FUNCTIONS: &[(&str, &str)] = &[
    ("diagramWasserstein", "diagram_wasserstein"),
    ("diagramBottleneck", "diagram_bottleneck"),
];

/// `message` with the npm function names it mentions in this package's.
pub fn python_names(message: &str) -> String {
    let mut out = message.to_string();
    for (npm, python) in FUNCTIONS {
        out = out.replace(npm, python);
    }
    out
}
