"""topolab-ot: optimal transport on the CPU, in float64 (type stubs)."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__version__: str
__all__: list[str]

def version() -> str: ...

@dataclass(frozen=True)
class SinkhornResult:
    f: NDArray[np.float64]
    g: NDArray[np.float64]
    transport_cost: float
    dual_value: float
    marginal_error: float
    iterations: int
    converged: bool

@dataclass(frozen=True)
class SinkhornDivergenceResult:
    divergence: float
    cost_xy: float
    cost_xx: float
    cost_yy: float
    converged: bool
    marginal_error: float
    iterations: int

@dataclass(frozen=True)
class UnbalancedResult:
    f: NDArray[np.float64]
    g: NDArray[np.float64]
    transport_cost: float
    mass: float
    iterations: int
    converged: bool

@dataclass(frozen=True)
class EmdResult:
    cost: float
    pivots: int
    support: NDArray[np.uint32]
    mass: NDArray[np.float64]
    u: NDArray[np.float64]
    v: NDArray[np.float64]
    plan: NDArray[np.float64]

@dataclass(frozen=True)
class EmdVerification:
    ok: bool
    reason: str

@dataclass(frozen=True)
class BarycenterResult:
    barycenter: NDArray[np.float64]
    iterations: int
    converged: bool
    change: float
    residual: float

@dataclass(frozen=True)
class EntropicGromovWassersteinResult:
    cost: float
    plan: NDArray[np.float64]
    iterations: int
    converged: bool
    change: float
    marginal_error: float

@dataclass(frozen=True)
class DiagramMatching:
    distance: float
    matching: NDArray[np.int32]

def pairwise_cost(
    x: ArrayLike, y: ArrayLike, *, metric: Literal["sqeuclidean", "euclidean", "minkowski"] = "sqeuclidean", p: float = 2
) -> NDArray[np.float64]: ...
def sinkhorn(
    a: ArrayLike,
    b: ArrayLike,
    M: ArrayLike,
    *,
    reg: float,
    max_iter: int = 10000,
    tol: float = 1e-9,
    epsilon_scaling: float = 0.5,
    method: Literal["sinkhorn_stabilized", "sinkhorn_knopp"] = "sinkhorn_stabilized",
    overrelaxation: bool = True,
) -> SinkhornResult: ...
def sinkhorn_plan(a: ArrayLike, b: ArrayLike, M: ArrayLike, f: ArrayLike, g: ArrayLike, reg: float) -> NDArray[np.float64]: ...
def sinkhorn_divergence(
    a: ArrayLike,
    b: ArrayLike,
    MXY: ArrayLike,
    MXX: ArrayLike,
    MYY: ArrayLike,
    *,
    reg: float,
    max_iter: int = 10000,
    tol: float = 1e-9,
    epsilon_scaling: float = 0.5,
) -> SinkhornDivergenceResult: ...
def sinkhorn_unbalanced(
    a: ArrayLike,
    b: ArrayLike,
    M: ArrayLike,
    *,
    reg: float,
    reg_m: float,
    max_iter: int = 10000,
    tol: float = 1e-10,
    epsilon_scaling: float = 0.5,
) -> UnbalancedResult: ...
def emd(a: ArrayLike, b: ArrayLike, M: ArrayLike, *, max_pivots: int = 0) -> EmdResult: ...
def emd_verify(a: ArrayLike, b: ArrayLike, M: ArrayLike, result: Any, *, tol: float = 1e-9) -> EmdVerification: ...
def wasserstein_1d(x: ArrayLike, y: ArrayLike, *, a: ArrayLike | None = None, b: ArrayLike | None = None, p: float = 1) -> float: ...
def sliced_wasserstein(
    x: ArrayLike, y: ArrayLike, *, projections: ArrayLike, a: ArrayLike | None = None, b: ArrayLike | None = None, p: float = 2
) -> float: ...
def random_directions(count: int, d: int, *, seed: int = 1) -> NDArray[np.float64]: ...
def barycenter(
    hists: ArrayLike,
    M: ArrayLike,
    weights: ArrayLike,
    *,
    reg: float,
    max_iter: int = 10000,
    tol: float = 1e-10,
    debiased: bool = False,
) -> BarycenterResult: ...
def entropic_gromov_wasserstein(
    C1: ArrayLike,
    C2: ArrayLike,
    a: ArrayLike,
    b: ArrayLike,
    *,
    reg: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
    inner_max_iter: int = 1000,
    initial_plan: ArrayLike | None = None,
) -> EntropicGromovWassersteinResult: ...
def diagram_wasserstein(D: ArrayLike, E: ArrayLike, *, order: float, internal_p: float = ...) -> DiagramMatching: ...
def diagram_bottleneck(D: ArrayLike, E: ArrayLike) -> DiagramMatching: ...
