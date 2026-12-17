"""topolab-ot: optimal transport on the CPU, in float64.

The functions of the npm package ``@topolab/ot`` (its CPU path), computed by
the same Rust engine (``topolab-ot`` on crates.io), called natively. Inputs
are NumPy arrays or anything ``numpy.asarray`` accepts; outputs are NumPy
arrays and frozen dataclasses. Weights and potentials are 1-D arrays; a cost
matrix between ``n`` sources and ``m`` targets is an ``(n, m)`` array (or its
``n * m`` entries, row-major, as npm takes it); a point cloud is an ``(n, d)``
array. Indices in error messages are flat row-major positions, as in npm.

A wrong type is a ``TypeError``; an argument out of range a ``ValueError``
whose message names the parameter; a failure inside the engine a
``RuntimeError``; a buffer that cannot be held a ``MemoryError``. Every
function releases the GIL while the engine runs.

References are cited as [n] and listed at https://topolab.ai/ot/docs/references/.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from . import _native

__all__ = [
    "__version__",
    "version",
    "pairwise_cost",
    "sinkhorn",
    "sinkhorn_plan",
    "sinkhorn_divergence",
    "sinkhorn_unbalanced",
    "emd",
    "emd_verify",
    "wasserstein_1d",
    "sliced_wasserstein",
    "random_directions",
    "barycenter",
    "entropic_gromov_wasserstein",
    "diagram_wasserstein",
    "diagram_bottleneck",
    "SinkhornResult",
    "SinkhornDivergenceResult",
    "UnbalancedResult",
    "EmdResult",
    "EmdVerification",
    "BarycenterResult",
    "EntropicGromovWassersteinResult",
    "DiagramMatching",
]

__version__: str = _native.version()

_U32_MAX = 0xFFFFFFFF
_SAFE = 2**53 - 1


def version() -> str:
    """The version of the package (equal to ``__version__``)."""
    return _native.version()


# ---------------------------------------------------------------- argument checks
#
# The checks of the npm package's TypeScript layer (packages/ot-wasm/src/check.ts),
# in the same order, with the same messages in this package's names.

_js = _native.js_number


def _kind(v: Any) -> str:
    """How a wrong value is described in a message."""
    if v is None:
        return "None"
    if isinstance(v, np.ndarray):
        return f"an array of {v.dtype}"
    if isinstance(v, (str, bytes)):
        return f"{type(v).__name__} {v!r}"
    if isinstance(v, (bool, np.bool_, numbers.Number)):
        return f"{type(v).__name__} {v}"
    return f"a {type(v).__name__}"


def _is_number(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _num(v: Any, name: str) -> float:
    """A number (any value; ranges are the engine's to check)."""
    if not _is_number(v):
        raise TypeError(f"{name} must be a number, got {_kind(v)}")
    try:
        return float(v)
    except OverflowError:  # an integer beyond the largest double
        return math.copysign(math.inf, int(v))


def _spell(v: Any, x: float) -> str:
    """``v`` as JavaScript's ``String`` spells the number it stands for."""
    if isinstance(v, numbers.Integral) and abs(int(v)) < 10**21:
        return str(int(v))
    return _js(x)


def _u32(v: Any, name: str, minimum: int) -> int:
    """An integer control in ``[minimum, 2**32 - 1]``."""
    x = _num(v, name)
    if isinstance(v, numbers.Integral):
        i = int(v)
        ok = minimum <= i <= _U32_MAX
    else:
        ok = math.isfinite(x) and x.is_integer() and minimum <= x <= _U32_MAX
        i = int(x) if ok else 0
    if not ok:
        raise ValueError(f"{name} must be an integer from {minimum} to {_U32_MAX}, got {_spell(v, x)}")
    return i


def _bool(v: Any, name: str) -> bool:
    if not isinstance(v, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean, got {_kind(v)}")
    return bool(v)


def _one_of(v: Any, name: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(v, str):
        raise TypeError(f"{name} must be a string, got {_kind(v)}")
    if v not in allowed:
        quoted = " or ".join(f'"{a}"' for a in allowed)
        raise ValueError(f'{name} must be {quoted}, got "{v}"')
    return v


def _array(v: Any, name: str) -> np.ndarray:
    """``v`` as a C-contiguous float64 array of any shape; entries must be numbers."""
    if isinstance(v, np.ndarray):
        arr = v
    else:
        if isinstance(v, (str, bytes)) or _is_number(v) or v is None or isinstance(v, (bool, np.bool_)):
            raise TypeError(f"{name} must be an array of numbers, got {_kind(v)}")
        try:
            arr = np.asarray(v)
        except (TypeError, ValueError) as e:
            raise TypeError(f"{name} must be an array of numbers, got {_kind(v)}") from e
    if arr.ndim == 0:
        raise TypeError(f"{name} must be an array of numbers, got {_kind(v)}")
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be an array of numbers, got an array of {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _vector(v: Any, name: str) -> np.ndarray:
    """A 1-D float64 array (weights, potentials, values on the line)."""
    arr = _array(v, name)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {arr.shape}")
    return arr


def _matrix(v: Any, name: str, n: int, m: int) -> np.ndarray:
    """An ``(n, m)`` matrix, or its ``n * m`` entries flat; returned flat."""
    arr = _array(v, name)
    if arr.ndim == 1:
        return arr
    if arr.shape != (n, m):
        raise ValueError(f"{name} must have shape ({n}, {m}), got {arr.shape}")
    return arr.reshape(-1)


def _cloud(v: Any, name: str) -> np.ndarray:
    """A point cloud: an ``(n, d)`` array with ``n >= 1`` and ``d >= 1``."""
    arr = _array(v, name)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array of n points by d coordinates, got shape {arr.shape}")
    if arr.shape[1] == 0:
        raise ValueError(f"{name} must have at least one coordinate per point, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must hold at least one point, got shape {arr.shape}")
    return arr


def _same_dimension(x: np.ndarray, y: np.ndarray) -> None:
    if y.shape[1] != x.shape[1]:
        raise ValueError(f"y.shape[1] must equal x.shape[1] ({x.shape[1]}), got {y.shape[1]}")


def _finite(v: np.ndarray, name: str) -> None:
    """A ``ValueError`` naming the first entry of ``v`` that is not finite (``name[i]``, flat)."""
    flat = v.reshape(-1)
    bad = np.flatnonzero(~np.isfinite(flat))
    if bad.size:
        i = int(bad[0])
        raise ValueError(f"{name}[{i}] must be finite, got {_js(float(flat[i]))}")


def _sized(length: int, expected: int, name: str, what: str) -> None:
    if length != expected:
        raise ValueError(f"{name} must have {what} ({expected}), got length {length}")


def _entropic(reg: Any, max_iter: Any, tol: Any, epsilon_scaling: Any) -> tuple[float, int, float, float]:
    """The options every entropic solver reads the same way."""
    r = _num(reg, "reg")
    it = _u32(max_iter, "max_iter", 0)
    t = _num(tol, "tol")
    s = _num(epsilon_scaling, "epsilon_scaling")
    if not (s == 0 or 0 < s < 1):
        raise ValueError(f"epsilon_scaling must be 0 or in (0, 1), got {_spell(epsilon_scaling, s)}")
    return r, it, t, s


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class SinkhornResult:
    """Result of :func:`sinkhorn`.

    Attributes:
        f: Dual potential on the sources, shape ``(n,)``.
        g: Dual potential on the targets, shape ``(m,)``.
        transport_cost: Transport cost ``<P, M>`` of the entropic plan (no entropy term).
        dual_value: Generalized KL dual ⟨a,f⟩ + ⟨b,g⟩ − ε(ΣP − Σa·Σb) at the returned potentials.
        marginal_error: L1 error of the plan's marginals at the end.
        iterations: Sweeps over all epsilon levels.
        converged: True exactly when the finite ``marginal_error`` is at most
            ``tol`` and ``transport_cost`` and ``dual_value`` are finite. The residual uses
            :func:`sinkhorn_plan`'s arithmetic and sequential marginal sums;
            ``tol=0`` requires an evaluated floating-point zero.
    """

    f: np.ndarray
    g: np.ndarray
    transport_cost: float
    dual_value: float
    marginal_error: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class SinkhornDivergenceResult:
    """Result of :func:`sinkhorn_divergence`.

    Attributes:
        divergence: Half the Sinkhorn loss, ``cost_xy - cost_xx / 2 - cost_yy / 2``.
        cost_xy: Transport cost of the solve between ``a`` and ``b``.
        cost_xx: Transport cost of the solve of ``a`` with itself.
        cost_yy: Transport cost of the solve of ``b`` with itself.
        converged: True only if all three solves converged and ``divergence`` is finite.
        marginal_error: The largest L1 marginal error of the three solves (NaN if any is NaN).
        iterations: Sweeps of the three solves together.
    """

    divergence: float
    cost_xy: float
    cost_xx: float
    cost_yy: float
    converged: bool
    marginal_error: float
    iterations: int


@dataclass(frozen=True)
class UnbalancedResult:
    """Result of :func:`sinkhorn_unbalanced`.

    Attributes:
        f: Dual potential on the sources, shape ``(n,)``.
        g: Dual potential on the targets, shape ``(m,)``.
        transport_cost: Transport cost ``<P, M>`` of the plan (no entropy or penalty terms).
        mass: Total mass of the plan.
        iterations: Sweeps over all epsilon levels.
        converged: Whether a sweep at the final epsilon moved no potential by
            more than ``tol * reg`` within ``max_iter`` sweeps there, with a
            finite ``transport_cost``, ``mass``, ``f`` and ``g``, and potentials that
            resolve epsilon: ``max |f_i| + max |g_j| < 2**52 * reg`` over the
            points of positive weight.
    """

    f: np.ndarray
    g: np.ndarray
    transport_cost: float
    mass: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class EmdResult:
    """Result of :func:`emd`: the optimal plan, sparse and dense, its cost and the dual potentials.

    Attributes:
        cost: Optimal cost ``<P, M>``.
        pivots: Network simplex pivots (0 when the assignment search solved the problem).
        support: Flat indices ``i * m + j`` of the plan's non-zero entries,
            increasing, ``uint32``; at most ``n + m - 1`` of them.
        mass: The plan's entries at ``support``.
        u: Dual potential on the sources, shape ``(n,)``.
        v: Dual potential on the targets, shape ``(m,)``.
        plan: The dense plan, shape ``(n, m)``.
    """

    cost: float
    pivots: int
    support: np.ndarray
    mass: np.ndarray
    u: np.ndarray
    v: np.ndarray
    plan: np.ndarray


@dataclass(frozen=True)
class EmdVerification:
    """Result of :func:`emd_verify`.

    Attributes:
        ok: Whether the certificate holds at ``tol``.
        reason: The first violated condition, naming the field; ``""`` when ``ok``.
    """

    ok: bool
    reason: str


@dataclass(frozen=True)
class BarycenterResult:
    """Result of :func:`barycenter`.

    Attributes:
        barycenter: The last iterate, shape ``(n,)``: a solution only when ``converged``.
        iterations: Iterations performed.
        converged: True only when ``change`` and ``residual`` both met ``tol``.
        change: L1 change of the histogram in the last iteration; ``inf`` after a single one.
        residual: Largest L1 marginal residual of the couplings (and, debiased,
            of the self-coupling) at the returned iterate.
    """

    barycenter: np.ndarray
    iterations: int
    converged: bool
    change: float
    residual: float


@dataclass(frozen=True)
class EntropicGromovWassersteinResult:
    """Result of :func:`entropic_gromov_wasserstein`.

    Attributes:
        cost: Gromov–Wasserstein discrepancy, the square loss
            ``sum (C1_ik - C2_jl)**2 P_ij P_kl`` at the returned plan,
            without a square root or a factor of one half.
        plan: The coupling, shape ``(n, m)``.
        iterations: Outer iterations.
        converged: A float64 outer step met ``tol`` with a converged inner solve
            and a feasible plan.
        change: Frobenius norm of the last outer step; ``inf`` when none ran.
        marginal_error: Largest L1 error of the plan's row and column marginals.
    """

    cost: float
    plan: np.ndarray
    iterations: int
    converged: bool
    change: float
    marginal_error: float


@dataclass(frozen=True)
class DiagramMatching:
    """Result of :func:`diagram_wasserstein` and :func:`diagram_bottleneck`.

    Attributes:
        distance: The distance; ``inf`` only when the essential parts cannot be matched.
        matching: Matched pairs ``(i, j)`` of point indices of ``D`` and ``E``,
            shape ``(k, 2)``, ``int32``, with ``-1`` for the diagonal. Empty when
            ``distance`` is ``inf``.
    """

    distance: float
    matching: np.ndarray


# ---------------------------------------------------------------- costs

_METRICS = ("sqeuclidean", "euclidean", "minkowski")


def pairwise_cost(x: Any, y: Any, *, metric: str = "sqeuclidean", p: float = 2) -> np.ndarray:
    """The ``(n, m)`` cost matrix between two point clouds of the same dimension.

    Args:
        x: Source points, shape ``(n, d)``, finite.
        y: Target points, shape ``(m, d)``, finite.
        metric: ``"sqeuclidean"`` ``|x - y|**2`` (default), ``"euclidean"``
            ``|x - y|``, or ``"minkowski"``, the Minkowski distance
            ``(sum_k |x_k - y_k|**p)**(1/p)``, as in SciPy's ``cdist`` and POT's
            ``ot.dist``. For the ``W_p`` ground cost ``|x - y|_p**p``, raise the
            entries to ``p``.
        p: Minkowski exponent, finite and at least 1. Read only for ``"minkowski"``.

    Returns:
        The costs, a float64 array of shape ``(n, m)``.

    Raises:
        ValueError: For a cloud that is not ``(n, d)`` with ``n, d >= 1``, clouds
            of different dimensions, a coordinate that is not finite, an unknown
            ``metric``, a bad ``p``, or a cost that is not representable (points
            ``1e200`` apart for ``"sqeuclidean"``, whose squares overflow).
        TypeError: For arguments of the wrong type.
    """
    X = _cloud(x, "x")
    Y = _cloud(y, "y")
    _same_dimension(X, Y)
    _finite(X, "x")
    _finite(Y, "y")
    met = _one_of(metric, "metric", _METRICS)
    pp = _num(p, "p")
    out = _native.pairwise_cost(X.reshape(-1), Y.reshape(-1), X.shape[1], _METRICS.index(met), pp if met == "minkowski" else 2.0)
    return out.reshape(X.shape[0], Y.shape[0])


# ---------------------------------------------------------------- entropic OT

_METHODS = ("sinkhorn_stabilized", "sinkhorn_knopp")


def sinkhorn(
    a: Any,
    b: Any,
    M: Any,
    *,
    reg: float,
    max_iter: int = 10000,
    tol: float = 1e-9,
    epsilon_scaling: float = 0.5,
    method: str = "sinkhorn_stabilized",
    overrelaxation: bool = True,
) -> SinkhornResult:
    """Entropic optimal transport between the weights ``a`` and ``b`` for the cost ``M`` [1, 2].

    ``a`` and ``b`` need equal total mass. Check ``converged`` before using the result.

    Args:
        a: Source weights, shape ``(n,)``, finite and non-negative.
        b: Target weights, shape ``(m,)``, of the same total mass.
        M: Cost matrix, shape ``(n, m)`` (or its ``n * m`` entries), finite.
        reg: Entropic regularisation epsilon > 0, in cost units. Required.
        max_iter: Most sweeps at the final epsilon, an integer >= 0.
        tol: Stopping tolerance on the L1 marginal error, finite and >= 0.
        epsilon_scaling: epsilon-scaling ratio in (0, 1), or 0 for none [7].
            Over-relaxed solves skip the schedule when the cost spread is below
            1500 epsilon, and return to it if the cold start stalls.
        method: ``"sinkhorn_stabilized"`` (default) [2]. Stabilized Sinkhorn scaling with absorption into the potentials and a log-domain fallback.
            ``"sinkhorn_knopp"``. Sinkhorn–Knopp multiplicative scaling of exp(−C/ε), with optional overrelaxation and a log-domain fallback for a vanishing kernel row or column.
        overrelaxation: Over-relaxed sweeps at the target epsilon [3, 4] (the
            same fixed point in fewer sweeps); ``False`` runs plain sweeps.

    Returns:
        A :class:`SinkhornResult`.

    Raises:
        ValueError: For weights that are not finite and non-negative, unequal
            masses (relative 1e-9), an ``M`` of the wrong size or with a
            non-finite entry, or an option out of range.
        TypeError: For arguments of the wrong type.

    References:
        [1] https://topolab.ai/ot/docs/references/#cuturi-2013
        [2] https://topolab.ai/ot/docs/references/#schmitzer-2019
        [3] https://topolab.ai/ot/docs/references/#thibault-et-al-2021
        [4] https://topolab.ai/ot/docs/references/#lehmann-et-al-2021
        [7] https://topolab.ai/ot/docs/references/#kosowsky-and-yuille-1994
    """
    r, it, t, s = _entropic(reg, max_iter, tol, epsilon_scaling)
    meth = _one_of(method, "method", _METHODS)
    over = _bool(overrelaxation, "overrelaxation")
    A = _vector(a, "a")
    B = _vector(b, "b")
    C = _matrix(M, "M", A.size, B.size)
    code = (1 if over else 3) if meth == "sinkhorn_knopp" else (0 if over else 2)
    cost, dual, err, iters, conv, f, g = _native.sinkhorn_solve(A, B, C, r, it, t, s, code)
    return SinkhornResult(f=f, g=g, transport_cost=cost, dual_value=dual, marginal_error=err, iterations=iters, converged=conv)


def sinkhorn_plan(a: Any, b: Any, M: Any, f: Any, g: Any, reg: float) -> np.ndarray:
    """The dense entropic plan ``P_ij = a_i b_j exp((f_i + g_j - M_ij) / reg)`` [2].

    From the potentials of :func:`sinkhorn` or :func:`sinkhorn_unbalanced`.

    Args:
        a: Source weights, shape ``(n,)``, finite and non-negative.
        b: Target weights, shape ``(m,)``, finite and non-negative.
        M: Cost matrix, shape ``(n, m)`` (or its ``n * m`` entries), finite.
        f: Source potential, shape ``(n,)``, finite.
        g: Target potential, shape ``(m,)``, finite.
        reg: The regularisation of the solve, positive and finite.

    Returns:
        The plan, a float64 array of shape ``(n, m)``.

    Raises:
        ValueError: For an entry of ``f``, ``g`` or ``M`` that is not finite
            (naming the first), bad weights, a bad ``reg``, mismatched sizes, or
            a plan entry that overflows (finite potentials too large for this
            ``M`` and ``reg``, such as ``f = [1e300, 0]``).
        TypeError: For arguments of the wrong type.

    References:
        [2] https://topolab.ai/ot/docs/references/#schmitzer-2019
    """
    A = _vector(a, "a")
    B = _vector(b, "b")
    C = _matrix(M, "M", A.size, B.size)
    F = _vector(f, "f")
    G = _vector(g, "g")
    _finite(F, "f")
    _finite(G, "g")
    _finite(C, "M")
    r = _num(reg, "reg")
    return _native.sinkhorn_plan(A, B, C, F, G, r).reshape(A.size, B.size)


def sinkhorn_divergence(
    a: Any,
    b: Any,
    MXY: Any,
    MXX: Any,
    MYY: Any,
    *,
    reg: float,
    max_iter: int = 10000,
    tol: float = 1e-9,
    epsilon_scaling: float = 0.5,
) -> SinkhornDivergenceResult:
    """Half the Sinkhorn loss [6], ``OT(a, b) - OT(a, a) / 2 - OT(b, b) / 2``.

    Each ``OT`` is the sharp Sinkhorn cost ``<P, C>`` of the entropic plan,
    matching POT's ``sinkhorn2``. Check ``converged`` (all three
    solves) before using the value.

    Args:
        a: Weights of the first measure, shape ``(n,)``.
        b: Weights of the second measure, shape ``(m,)``, of the same total mass.
        MXY: Costs between the supports of ``a`` and ``b``, shape ``(n, m)``.
        MXX: Costs of the support of ``a`` with itself, shape ``(n, n)``.
        MYY: Costs of the support of ``b`` with itself, shape ``(m, m)``.
        reg, max_iter, tol, epsilon_scaling: As for :func:`sinkhorn`.

    Returns:
        A :class:`SinkhornDivergenceResult`.

    Raises:
        ValueError: As :func:`sinkhorn`, naming the cost matrix at fault.
        TypeError: For arguments of the wrong type.

    References:
        [6] https://topolab.ai/ot/docs/references/#genevay-peyré-and-cuturi-2018
    """
    r, it, t, s = _entropic(reg, max_iter, tol, epsilon_scaling)
    A = _vector(a, "a")
    B = _vector(b, "b")
    XY = _matrix(MXY, "MXY", A.size, B.size)
    XX = _matrix(MXX, "MXX", A.size, A.size)
    YY = _matrix(MYY, "MYY", B.size, B.size)
    d, cxy, cxx, cyy, conv, err, iters = _native.sinkhorn_divergence(A, B, XY, XX, YY, r, it, t, s)
    return SinkhornDivergenceResult(divergence=d, cost_xy=cxy, cost_xx=cxx, cost_yy=cyy, converged=conv, marginal_error=err, iterations=iters)


def sinkhorn_unbalanced(
    a: Any,
    b: Any,
    M: Any,
    *,
    reg: float,
    reg_m: float,
    max_iter: int = 10000,
    tol: float = 1e-10,
    epsilon_scaling: float = 0.5,
) -> UnbalancedResult:
    """KL-unbalanced entropic optimal transport: the plan's marginals are penalised by ``reg_m`` instead of fixed [24, 25].

    Args:
        a: Source weights, shape ``(n,)``, finite and non-negative.
        b: Target weights, shape ``(m,)``, finite and non-negative.
        M: Cost matrix, shape ``(n, m)`` (or its ``n * m`` entries), finite.
        reg: Entropic regularisation epsilon > 0. Required.
        reg_m: KL penalty rho > 0 on each marginal (POT's ``reg_m``); ``inf``
            is balanced transport, which needs equal masses. Required.
        max_iter: Most sweeps at the final epsilon, an integer >= 0.
        tol: Stop when a sweep at the final epsilon moves no potential by more
            than ``tol * reg``, finite and >= 0 (a fixed-point residual, not a
            marginal error).
        epsilon_scaling: As for :func:`sinkhorn`.

    Returns:
        An :class:`UnbalancedResult`.

    Raises:
        ValueError: For bad weights, an ``M`` of the wrong size or with a
            non-finite entry, or an option out of range.
        TypeError: For arguments of the wrong type.

    References:
        [24] https://topolab.ai/ot/docs/references/#chizat-et-al-2018
        [25] https://topolab.ai/ot/docs/references/#séjourné-et-al-2019
    """
    r, it, t, s = _entropic(reg, max_iter, tol, epsilon_scaling)
    rm = _num(reg_m, "reg_m")
    A = _vector(a, "a")
    B = _vector(b, "b")
    C = _matrix(M, "M", A.size, B.size)
    cost, mass, iters, conv, f, g = _native.unbalanced_solve(A, B, C, r, rm, it, t, s)
    return UnbalancedResult(f=f, g=g, transport_cost=cost, mass=mass, iterations=iters, converged=conv)


# ---------------------------------------------------------------- exact OT


def emd(a: Any, b: Any, M: Any, *, max_pivots: int = 0) -> EmdResult:
    """Exact optimal transport (the transportation LP) by network simplex [9, 11, 12].

    The solver rescales extreme costs by powers of two and restores the cost
    and potentials in the original units.

    Square problems up to n = 512 with equal masses are first solved as
    assignments by shortest augmenting paths [8] and come with an exact
    certificate of optimality (``pivots`` is then 0). ``a`` and ``b`` need equal
    total mass (relative 1e-9). The solver rescales the target to
    ``b' = b * sum(a) / sum(b)`` and rounds individual masses within
    ``2**-52 * sum(a)`` of ``a`` and ``b'`` before balancing the rounded totals.

    Args:
        a: Source weights, shape ``(n,)``, finite and non-negative with a positive total.
        b: Target weights, shape ``(m,)``, of the same total mass.
        M: Cost matrix, shape ``(n, m)`` (or its ``n * m`` entries), finite.
        max_pivots: Maximum number of network simplex pivots. The default
            ``0`` selects ``max(1000, 100 * (n + m) * max(n, m))``.

    Returns:
        An :class:`EmdResult`.

    Raises:
        ValueError: For bad weights, unequal masses, an ``M`` of the wrong size
            or with a non-finite entry, a bad ``max_pivots``, or arithmetic
            outside the floating-point range in the solve or its result.
        RuntimeError: When the solver needs more pivots than the limit.
        TypeError: For arguments of the wrong type.

    References:
        [9] https://topolab.ai/ot/docs/references/#orlin-1997
        [11] https://topolab.ai/ot/docs/references/#grigoriadis-1986
        [12] https://topolab.ai/ot/docs/references/#bonneel-et-al-2011
        [8] https://topolab.ai/ot/docs/references/#jonker-and-volgenant-1987
    """
    A = _vector(a, "a")
    B = _vector(b, "b")
    C = _matrix(M, "M", A.size, B.size)
    mp = _u32(max_pivots, "max_pivots", 0)
    cost, pivots, support, mass, u, v, plan = _native.emd(A, B, C, mp)
    return EmdResult(cost=cost, pivots=pivots, support=support, mass=mass, u=u, v=v, plan=plan.reshape(A.size, B.size))


_RESULT_KEYS = ("cost", "pivots", "support", "mass", "u", "v", "plan")


def _numbers(v: Any) -> np.ndarray:
    """The values of an array, flat, as float64, with every entry that is not a number as NaN."""
    arr = v if isinstance(v, np.ndarray) else np.asarray(v, dtype=object)
    if arr.dtype.kind in "iuf":
        return np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)
    if arr.dtype.kind != "O":
        return np.full(arr.size, math.nan)
    return np.array([float(x) if _is_number(x) else math.nan for x in arr.reshape(-1)], dtype=np.float64)


def _field(result: Any, name: str) -> Any:
    if isinstance(result, Mapping):
        return result.get(name)
    return getattr(result, name, None)


def _array_like(v: Any) -> bool:
    return isinstance(v, (np.ndarray, list, tuple))


def emd_verify(a: Any, b: Any, M: Any, result: Any, *, tol: float = 1e-9) -> EmdVerification:
    """Check the LP-duality certificate of an :func:`emd` result without running the solver's code [14, 15].

    With ``b' = b * sum(a) / sum(b)``, the plan's marginals ``r``, ``c``, reduced
    costs ``R_ij = M_ij - u_i - v_j`` (evaluated with error-free sums),
    ``S = sum P_ij |M_ij|``, ``G = sum P_ij |R_ij|`` and
    ``V = sum min(r_i, c_j) * max(0, -R_ij - tol * |M_ij|)``, the certificate
    holds when the shapes match, ``plan``, ``u``, ``v`` and ``cost`` are finite,
    ``|r_i - a_i| < tol * sum(a)``, ``|c_j - b'_j| < tol * sum(a)`` (for
    ``tol > 0`` at least the smallest positive double; ``tol = 0`` never
    holds), ``P >= 0``, ``|<P, M> - cost| <= tol * S`` and ``G + V <= tol * S``,
    checked in that order; ``reason`` names the first that fails. Then every
    plan ``Q`` with the marginals of ``P`` has
    ``<P, M> <= <Q, M> + tol * (S + <Q, |M|>)``.

    The certificate is about the plan it is given: :func:`emd` returns a plan
    with marginals ``a`` and ``b'`` up to integer rounding and balancing.

    Args:
        a: Source weights, shape ``(n,)``.
        b: Target weights, shape ``(m,)``.
        M: Cost matrix, shape ``(n, m)`` (or its ``n * m`` entries).
        result: An :class:`EmdResult`, a mapping with (some of) its keys, or
            any object with the attributes ``plan``, ``cost``, ``u`` and ``v``;
            those four are read.
        tol: Tolerance, finite and >= 0.

    Returns:
        An :class:`EmdVerification`. A defect of ``result``'s values (an entry
        that is not finite or not a number, a ``cost`` that is not a number, a
        wrong length, a negative plan entry) is a violation, never an exception.

    Raises:
        ValueError: For weights that are not finite and non-negative with a
            positive finite total, masses that differ by more than a relative
            1e-9, an ``M`` of the wrong length or with a non-finite entry, and a
            ``tol`` that is not finite and non-negative.
        TypeError: For a ``result`` that is a mapping with a key an
            :class:`EmdResult` does not have, or whose ``plan``, ``u`` or ``v``
            is not an array; for other arguments of the wrong type.

    References:
        [14] https://topolab.ai/ot/docs/references/#ahuja-magnanti-and-orlin-1993
        [15] https://topolab.ai/ot/docs/references/#knuth-1997
    """
    A = _vector(a, "a")
    B = _vector(b, "b")
    C = _matrix(M, "M", A.size, B.size)
    t = _num(tol, "tol")
    # checked before the result's types, as the engine does before the weights
    if not (t >= 0) or not math.isfinite(t):
        raise ValueError(f"tol must be finite and non-negative, got {_spell(tol, t)}")
    if result is None or not (isinstance(result, (Mapping, EmdResult)) or all(hasattr(result, k) for k in ("plan", "cost", "u", "v"))):
        raise TypeError(f"result must be an emd result, got {_kind(result)}")
    if isinstance(result, Mapping):
        for k in result:
            if k not in _RESULT_KEYS:
                near = next((q for q in _RESULT_KEYS if isinstance(k, str) and q.lower() == k.lower()), None)
                hint = "" if near is None else f' (did you mean "{near}"?)'
                raise TypeError(f'emd_verify: unknown key "{k}" in result{hint}')
    fields = {k: _field(result, k) for k in ("plan", "u", "v")}
    for k, v in fields.items():
        if not _array_like(v):
            raise TypeError(f"result.{k} must be an array of numbers, got {_kind(v)}")
    cost = _field(result, "cost")
    is_number = _is_number(cost)
    reason = _native.emd_verify(
        A, B, C, _numbers(fields["plan"]), float(cost) if is_number else math.nan, _numbers(fields["u"]), _numbers(fields["v"]), t
    )
    if not is_number and reason == "reported cost NaN is not finite":
        return EmdVerification(ok=False, reason=f"reported cost is not a number, got {_kind(cost)}")
    return EmdVerification(ok=reason == "", reason=reason)


# ---------------------------------------------------------------- 1-D and sliced


def wasserstein_1d(x: Any, y: Any, *, a: Any = None, b: Any = None, p: float = 1) -> float:
    """``W_p**p``, the optimal cost for the ground cost ``|x - y|**p``, between weighted point sets on the line [16].

    The p-th power of the distance, as POT's ``wasserstein_1d`` returns it (take
    the p-th root for ``W_p``).

    Args:
        x: Values of the first set, shape ``(n,)``, finite, at least one.
        y: Values of the second set, shape ``(m,)``, finite, at least one.
        a: Weights of ``x`` (default uniform); normalised internally, so any positive total.
        b: Weights of ``y`` (default uniform); normalised internally.
        p: Ground-cost exponent, finite and >= 1 (POT's default, 1).

    Returns:
        ``W_p**p`` as a float.

    Raises:
        ValueError: For an empty set, a value that is not finite, weights of the
            wrong length or not finite and non-negative with a positive total, a
            bad ``p``, or a cost that is not representable.
        TypeError: For arguments of the wrong type.

    References:
        [16] https://topolab.ai/ot/docs/references/#villani-2003
    """
    X = _vector(x, "x")
    Y = _vector(y, "y")
    if X.size == 0:
        raise ValueError("x is empty")
    if Y.size == 0:
        raise ValueError("y is empty")
    _finite(X, "x")
    _finite(Y, "y")
    A = np.ones(X.size) if a is None else _vector(a, "a")
    B = np.ones(Y.size) if b is None else _vector(b, "b")
    _sized(A.size, X.size, "a", "one weight per value of x")
    _sized(B.size, Y.size, "b", "one weight per value of y")
    return _native.wasserstein_1d_solve(X, Y, A, B, _num(p, "p"))


def sliced_wasserstein(x: Any, y: Any, *, projections: Any, a: Any = None, b: Any = None, p: float = 2) -> float:
    """The sliced Wasserstein distance ``(mean over the directions of W_p**p)**(1/p)`` between two point clouds [17, 18].

    Over the given unit directions: a distance, as POT's
    ``sliced_wasserstein_distance`` returns it.

    Args:
        x: Source points, shape ``(n, d)``, finite.
        y: Target points, shape ``(m, d)``, finite.
        projections: Unit directions, shape ``(count, d)`` (from
            :func:`random_directions`, or your own), or their ``count * d``
            entries. Required.
        a: Weights of ``x`` (default uniform); normalised internally.
        b: Weights of ``y`` (default uniform); normalised internally.
        p: Ground-cost exponent, finite and >= 1 (POT's default, 2).

    Returns:
        The distance as a float.

    Raises:
        ValueError: For clouds that are not ``(n, d)`` or of different
            dimensions, projections that are not whole directions of ``d``
            coordinates, an entry that is not finite, weights of the wrong
            length, a bad ``p``, or a cost that is not representable.
        TypeError: For arguments of the wrong type.

    References:
        [17] https://topolab.ai/ot/docs/references/#rabin-et-al-2011
        [18] https://topolab.ai/ot/docs/references/#bonneel-et-al-2015
    """
    X = _cloud(x, "x")
    Y = _cloud(y, "y")
    _same_dimension(X, Y)
    d = X.shape[1]
    P = _array(projections, "projections")
    if P.ndim > 2 or (P.ndim == 2 and P.shape[1] != d):
        raise ValueError(f"projections must hold directions of {d} coordinates, got shape {P.shape}")
    P = P.reshape(-1)
    if P.size == 0 or P.size % d != 0:
        raise ValueError(f"projections must hold a positive whole number of directions of {d} coordinates, got length {P.size}")
    _finite(X, "x")
    _finite(Y, "y")
    _finite(P, "projections")
    n, m = X.shape[0], Y.shape[0]
    A = np.ones(n) if a is None else _vector(a, "a")
    B = np.ones(m) if b is None else _vector(b, "b")
    _sized(A.size, n, "a", "one weight per point of x")
    _sized(B.size, m, "b", "one weight per point of y")
    return _native.sliced_wasserstein_solve(X.reshape(-1), Y.reshape(-1), d, A, B, P, _num(p, "p"))


def random_directions(count: int, d: int, *, seed: int = 1) -> np.ndarray:
    """``count`` unit directions in ``d`` dimensions, uniform on the sphere and reproducible from ``seed``.

    The ``projections`` of :func:`sliced_wasserstein`. d = 2 normalises a
    uniform point of the unit disc; d = 3 maps it to the sphere by the
    disc-to-sphere map [21]; d >= 4 normalises standard normals from the polar
    method [22]; d = 1 gives +1 or -1. Disc points are drawn by rejection from
    pairs of 32-bit outputs of xoshiro128** [19] scaled to [-1, 1), seeded by
    splitmix32 [20]. The logarithm is fdlibm's [23], not the host's, so a seed
    gives the same bits wherever it runs, and the same as the npm package.

    Args:
        count: Number of directions, an integer >= 1.
        d: Dimension, an integer >= 1. ``count * d`` must be at most ``2**31 - 1``.
        seed: Any integer of magnitude at most ``2**53 - 1``, taken modulo ``2**32``.

    Returns:
        A float64 array of shape ``(count, d)``.

    Raises:
        ValueError: For a ``count`` or ``d`` out of range, a ``seed`` that is
            not a safe integer, or ``count * d`` above ``2**31 - 1``.
        MemoryError: When the directions cannot be held.
        TypeError: For arguments of the wrong type.

    References:
        [21] https://topolab.ai/ot/docs/references/#marsaglia-1972
        [22] https://topolab.ai/ot/docs/references/#marsaglia-and-bray-1964
        [19] https://topolab.ai/ot/docs/references/#blackman-and-vigna-2021
        [20] https://topolab.ai/ot/docs/references/#steele-lea-and-flood-2014
        [23] https://topolab.ai/ot/docs/references/#sun-microsystems-1993
    """
    c = _u32(count, "count", 1)
    dd = _u32(d, "d", 1)
    s = _num(seed, "seed")
    if isinstance(seed, numbers.Integral):
        safe = abs(int(seed)) <= _SAFE
    else:
        safe = math.isfinite(s) and s.is_integer() and abs(s) <= _SAFE
    if not safe:
        raise ValueError(f"seed must be a safe integer, got {_spell(seed, s)}")
    if c * dd > 0x7FFFFFFF:
        raise ValueError(f"count · d must be at most 2147483647, got {c} · {dd}")
    return _native.random_directions(c, dd, float(int(seed)) if isinstance(seed, numbers.Integral) else s).reshape(c, dd)


# ---------------------------------------------------------------- barycenters and Gromov–Wasserstein


def barycenter(
    hists: Any,
    M: Any,
    weights: Any,
    *,
    reg: float,
    max_iter: int = 10000,
    tol: float = 1e-10,
    debiased: bool = False,
) -> BarycenterResult:
    """Fixed-support entropic barycenter of ``k`` histograms on ``n`` points [26, 27].

    Plain iterative Bregman projections are stable; ``debiased=True`` is
    experimental [28]. Check ``converged``: an exhausted ``max_iter`` returns the
    last iterate.

    Args:
        hists: The histograms, shape ``(k, n)`` (one 1-D histogram is ``k = 1``),
            all of one mass.
        M: The cost matrix of the support, shape ``(n, n)`` (or its ``n * n`` entries).
        weights: Weights of the histograms, shape ``(k,)``, non-negative with a
            positive total; normalised to sum 1 (only their ratios matter).
        reg: Entropic regularisation epsilon > 0. Required.
        max_iter: Most iterations, an integer >= 1.
        tol: Tolerance on both the histogram change and the coupling residual,
            finite and >= 0.
        debiased: Experimental: the debiased barycenter.

    Returns:
        A :class:`BarycenterResult`.

    Raises:
        ValueError: For histograms that are not ``(k, n)`` with ``k, n >= 1``,
            weights of the wrong length or invalid, histograms of unequal mass,
            an ``M`` of the wrong size or with a non-finite entry, or an option
            out of range.
        TypeError: For arguments of the wrong type.

    References:
        [26] https://topolab.ai/ot/docs/references/#benamou-et-al-2015
        [27] https://topolab.ai/ot/docs/references/#cuturi-and-doucet-2014
        [28] https://topolab.ai/ot/docs/references/#janati-cuturi-and-gramfort-2020
    """
    r = _num(reg, "reg")
    it = _u32(max_iter, "max_iter", 1)
    t = _num(tol, "tol")
    deb = _bool(debiased, "debiased")
    H = _array(hists, "hists")
    if H.ndim > 2:
        raise ValueError(f"hists must be a 2-D array of k histograms by n bins, got shape {H.shape}")
    if H.ndim == 1:
        H = H.reshape(1, -1)
    n = H.shape[1]
    if n == 0:
        raise ValueError(f"hists must hold histograms of at least one bin, got shape {H.shape}")
    W = _vector(weights, "weights")
    if H.size == 0:
        raise ValueError(f"hists must hold whole histograms of n = {n} bins (a positive multiple of {n} entries), got length 0")
    _sized(W.size, H.shape[0], "weights", "one weight per histogram")
    C = _matrix(M, "M", n, n)
    iters, conv, change, residual, bar = _native.barycenter_solve(H.reshape(-1), n, C, W, r, it, t, deb)
    return BarycenterResult(barycenter=bar, iterations=iters, converged=conv, change=change, residual=residual)


def entropic_gromov_wasserstein(
    C1: Any,
    C2: Any,
    a: Any,
    b: Any,
    *,
    reg: float,
    max_iter: int = 1000,
    tol: float = 1e-9,
    inner_max_iter: int = 1000,
    initial_plan: Any = None,
) -> EntropicGromovWassersteinResult:
    """Entropic Gromov–Wasserstein (experimental) between ``(C1, a)`` and ``(C2, b)``, in POT's argument order [29, 30].

    Structure matrices C₁ and C₂ carry weights p and q respectively. TS and Python take (C1, C2, a, b) with a = p and b = q. Rust takes (d1, p, d2, q).

    The plan can depend on the start. Convergence does not guarantee a local
    minimum. ``inner_max_iter`` bounds each inner Sinkhorn solve, and an exhausted
    one keeps ``converged`` false.

    Args:
        C1: Symmetric structure matrix of the first space, shape ``(n, n)``, finite.
        C2: Symmetric structure matrix of the second space, shape ``(m, m)``, finite.
        a: Weights on the first space, shape ``(n,)``.
        b: Weights on the second space, shape ``(m,)``, of the same total mass.
        reg: Entropic regularisation epsilon > 0 of the inner Sinkhorn solves. Required.
        max_iter: Most outer iterations, an integer >= 0.
        tol: Stop when the Frobenius norm of the plan's change is at most ``tol`` (finite, >= 0).
        inner_max_iter: Most sweeps of each inner Sinkhorn solve, an integer >= 0.
        initial_plan: A coupling of ``a`` and ``b``, shape ``(n, m)``, to start
            from instead of ``a b^T / sum(a)``; different starts can reach
            different stationary points.

    Returns:
        A :class:`EntropicGromovWassersteinResult`.

    Raises:
        ValueError: For structure matrices of the wrong size, not finite or not
            symmetric, bad weights, a bad initial plan, an option out of range,
            or an objective that overflows.
        TypeError: For arguments of the wrong type.

    References:
        [29] https://topolab.ai/ot/docs/references/#mémoli-2011
        [30] https://topolab.ai/ot/docs/references/#peyré-cuturi-and-solomon-2016
    """
    r = _num(reg, "reg")
    it = _u32(max_iter, "max_iter", 0)
    t = _num(tol, "tol")
    inner = _u32(inner_max_iter, "inner_max_iter", 0)
    A = _vector(a, "a")
    B = _vector(b, "b")
    start = np.zeros(0) if initial_plan is None else _matrix(initial_plan, "initial_plan", A.size, B.size)
    X = _matrix(C1, "C1", A.size, A.size)
    Y = _matrix(C2, "C2", B.size, B.size)
    cost, iters, conv, change, err, plan = _native.gromov_solve(X, Y, A, B, r, it, t, inner, start)
    return EntropicGromovWassersteinResult(cost=cost, plan=plan.reshape(A.size, B.size), iterations=iters, converged=conv, change=change, marginal_error=err)


# ---------------------------------------------------------------- persistence diagrams


def _diagram(v: Any, name: str) -> np.ndarray:
    """A diagram: ``(k, 2)`` points ``(birth, death)``, or their ``2 k`` entries flat."""
    arr = _array(v, name)
    if arr.ndim > 2 or (arr.ndim == 2 and arr.shape[1] != 2):
        raise ValueError(f"{name} must hold (birth, death) pairs, an array of shape (k, 2), got shape {arr.shape}")
    arr = arr.reshape(-1)
    if arr.size % 2 != 0:
        raise ValueError(f"{name} must hold (birth, death) pairs, an even number of entries, got length {arr.size}")
    return arr


def _matching(out: tuple[float, np.ndarray]) -> DiagramMatching:
    distance, pairs = out
    return DiagramMatching(distance=distance, matching=pairs.reshape(-1, 2))


def diagram_wasserstein(D: Any, E: Any, *, order: float, internal_p: float = math.inf) -> DiagramMatching:
    """The exact Wasserstein distance of order ``order`` between two persistence diagrams of one homology dimension [31].

    Essential points (``death = inf``) are matched among their own kind by their
    finite coordinate; differing counts give ``inf`` (as GUDHI and Hera).
    Distances between points and to the diagonal are computed without overflow
    or underflow wherever they are representable. The distance is returned only
    when the powers it is summed from are representable: as
    ``W_q(kD, kE) = k W_q(D, E)``, scaling the diagrams or a lower ``order``
    brings them into range. Dense finite-point costs are limited to 16,777,216
    entries (about 4,096 finite points per side). The powers are musl's
    ``pow``, so the bits and the matching are those of the npm package and of
    ``@topolab/tda``.

    Args:
        D: The first diagram, shape ``(k, 2)`` of ``(birth, death)`` points (or
            its ``2 k`` entries); ``death = inf`` for a class that persists.
        E: The second diagram, the same way.
        order: The Wasserstein order q, finite and >= 1. Required: GUDHI
            defaults to 1, Dionysus and giotto-tda to 2.
        internal_p: The ground metric ``L_p`` between points, >= 1 or ``inf``
            (GUDHI's default, ``inf``).

    Returns:
        A :class:`DiagramMatching`.

    Raises:
        ValueError: For a diagram that is not ``(birth, death)`` pairs with
            ``birth <= death``, no NaN, ``birth < inf`` and ``death > -inf``; a
            bad ``order`` or ``internal_p``; a distance whose powers overflow or
            underflow (the message says which); or more than 16,777,216 cost
            entries (use fewer points, or :func:`diagram_bottleneck`).
        TypeError: For arguments of the wrong type.

    References:
        [31] https://topolab.ai/ot/docs/references/#mileyko-mukherjee-and-harer-2011
    """
    q = _num(order, "order")
    ip = _num(internal_p, "internal_p")
    return _matching(_native.diagram_wasserstein(_diagram(D, "D"), _diagram(E, "E"), q, ip))


def diagram_bottleneck(D: Any, E: Any) -> DiagramMatching:
    """The exact bottleneck distance (L-infinity ground metric) between two persistence diagrams, with an optimal matching [33, 34].

    Essential points are matched as by :func:`diagram_wasserstein`, and
    differing counts give ``inf``. Distances between finite points and to the
    diagonal never overflow; a finite distance that a double cannot hold
    (matched essential points about ``1e308`` apart) raises ``ValueError``.

    Args:
        D: The first diagram, shape ``(k, 2)`` of ``(birth, death)`` points (or its ``2 k`` entries).
        E: The second diagram, the same way.

    Returns:
        A :class:`DiagramMatching`.

    Raises:
        ValueError: For a diagram that is not valid ``(birth, death)`` pairs, or
            a distance that a double cannot hold.
        TypeError: For arguments of the wrong type.

    References:
        [33] https://topolab.ai/ot/docs/references/#efrat-itai-and-katz-2001
        [34] https://topolab.ai/ot/docs/references/#kerber-morozov-and-nigmetov-2017
    """
    return _matching(_native.diagram_bottleneck(_diagram(D, "D"), _diagram(E, "E")))
