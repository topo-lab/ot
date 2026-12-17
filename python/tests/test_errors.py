"""Errors of the Python layer: wrong types, NumPy shapes, ``emd_verify``'s result, memory.

The npm package's ``RangeError`` paths (argument out of range) are compared
message for message by the oracle tests. Here: the ``TypeError`` paths (whose
npm messages describe JavaScript values), the shapes NumPy arrays add, and the
cases the oracle cannot record.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import topolab_ot as ot

A = np.array([0.5, 0.5])
M = np.array([[0.0, 1.0], [1.0, 0.0]])
X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


def raises(kind, message, f, *args, **kwargs):
    with pytest.raises(kind) as info:
        f(*args, **kwargs)
    assert type(info.value) is kind
    assert str(info.value) == message
    return info.value


# ---------------------------------------------------------------- types


@pytest.mark.parametrize(
    "value, kind",
    [("1", "str '1'"), (None, "None"), (True, "bool True"), ([1.0], "a list"), (1 + 2j, "complex (1+2j)")],
)
def test_a_number_option_of_the_wrong_type(value, kind):
    raises(TypeError, f"reg must be a number, got {kind}", ot.sinkhorn, A, A, M, reg=value)


def test_option_types():
    raises(TypeError, "max_iter must be a number, got None", ot.sinkhorn, A, A, M, reg=1, max_iter=None)
    raises(TypeError, "metric must be a string, got int 3", ot.pairwise_cost, X, X, metric=3)
    raises(TypeError, "method must be a string, got None", ot.sinkhorn, A, A, M, reg=1, method=None)
    raises(TypeError, "overrelaxation must be a boolean, got int 1", ot.sinkhorn, A, A, M, reg=1, overrelaxation=1)
    raises(TypeError, "debiased must be a boolean, got str 'yes'", ot.barycenter, A, M, [1], reg=1, debiased="yes")
    raises(TypeError, "reg_m must be a number, got str 'inf'", ot.sinkhorn_unbalanced, A, A, M, reg=1, reg_m="inf")
    raises(TypeError, "seed must be a number, got None", ot.random_directions, 2, 2, seed=None)
    raises(TypeError, "count must be a number, got str '3'", ot.random_directions, "3", 2)
    raises(TypeError, "order must be a number, got None", ot.diagram_wasserstein, [], [], order=None)
    raises(TypeError, "p must be a number, got str '2'", ot.wasserstein_1d, [1.0], [2.0], p="2")


def test_numpy_scalars_and_integral_floats_are_numbers():
    r = ot.sinkhorn(A, A, M, reg=np.float32(0.5), max_iter=np.int64(100), tol=np.float64(1e-9))
    assert r.converged
    assert ot.sinkhorn(A, A, M, reg=0.5, max_iter=100.0).transport_cost == r.transport_cost
    assert np.array_equal(ot.random_directions(np.int32(3), 2.0, seed=np.uint8(7)), ot.random_directions(3, 2, seed=7))


def test_unknown_options_are_refused():
    with pytest.raises(TypeError, match="maxIter"):
        ot.sinkhorn(A, A, M, reg=1, maxIter=10)
    with pytest.raises(TypeError, match="reg"):
        ot.sinkhorn(A, A, M)  # reg is required, as in npm


@pytest.mark.parametrize(
    "value, message",
    [
        ("ab", "a must be an array of numbers, got str 'ab'"),
        (3.0, "a must be an array of numbers, got float 3.0"),
        (None, "a must be an array of numbers, got None"),
        (np.float64(2), "a must be an array of numbers, got float64 2.0"),
        ([1, None], "a must be an array of numbers, got an array of object"),
        (["1", "2"], "a must be an array of numbers, got an array of <U1"),
        ([True, False], "a must be an array of numbers, got an array of bool"),
        (np.array([1 + 0j, 1]), "a must be an array of numbers, got an array of complex128"),
        (np.array(0.5), "a must be an array of numbers, got an array of float64"),
    ],
)
def test_arrays_of_numbers_only(value, message):
    raises(TypeError, message, ot.emd, value, A, M)


def test_ragged_input():
    with pytest.raises((TypeError, ValueError)):
        ot.pairwise_cost([[0.0, 1.0], [2.0]], X)


def test_integer_and_float32_arrays_are_converted():
    a = np.array([1, 1], dtype=np.int64)
    r = ot.emd(a, a, M.astype(np.float32))
    assert r.cost == ot.emd(a.astype(float), a.astype(float), M).cost
    # non-contiguous and Fortran-ordered inputs read the same values
    big = np.asfortranarray(np.arange(12.0).reshape(3, 4))
    assert np.array_equal(ot.pairwise_cost(big, big[:, ::-1].copy()), ot.pairwise_cost(np.ascontiguousarray(big), big[:, ::-1]))


# ---------------------------------------------------------------- shapes


def test_point_cloud_shapes():
    raises(ValueError, "x must be a 2-D array of n points by d coordinates, got shape (3,)", ot.pairwise_cost, [1.0, 2.0, 3.0], X)
    raises(ValueError, "y must hold at least one point, got shape (0, 2)", ot.pairwise_cost, X, np.zeros((0, 2)))
    raises(ValueError, "x must have at least one coordinate per point, got shape (3, 0)", ot.pairwise_cost, np.zeros((3, 0)), X)
    raises(ValueError, "y.shape[1] must equal x.shape[1] (2), got 3", ot.sliced_wasserstein, X, np.zeros((2, 3)), projections=[1.0, 0.0])
    raises(ValueError, "x[3] must be finite, got NaN", ot.pairwise_cost, [[0.0, 0.0], [0.0, math.nan]], X)


def test_matrix_shapes():
    a, b = np.full(2, 0.5), np.full(3, 1 / 3)
    raises(ValueError, "M must have shape (2, 3), got (3, 2)", ot.emd, a, b, np.zeros((3, 2)))
    raises(ValueError, "M must have shape (2, 3), got (2, 3, 1)", ot.sinkhorn, a, b, np.zeros((2, 3, 1)), reg=1)
    raises(ValueError, "MXX must have shape (2, 2), got (3, 3)", ot.sinkhorn_divergence, a, b, np.zeros((2, 3)), np.zeros((3, 3)), np.zeros((3, 3)), reg=1)
    raises(ValueError, "C2 must have shape (3, 3), got (2, 2)", ot.entropic_gromov_wasserstein, M, M, a, b, reg=1)
    raises(ValueError, "initial_plan must have shape (2, 2), got (1, 4)", ot.entropic_gromov_wasserstein, M, M, a, a, reg=1, initial_plan=np.zeros((1, 4)))
    raises(ValueError, "a must be a 1-D array, got shape (1, 2)", ot.emd, [[0.5, 0.5]], a, M)
    # the flat form of npm is accepted and gives the same result
    assert ot.emd(a, b, np.arange(6.0)).cost == ot.emd(a, b, np.arange(6.0).reshape(2, 3)).cost


def test_other_shapes():
    raises(ValueError, "D must hold (birth, death) pairs, an array of shape (k, 2), got shape (2, 3)", ot.diagram_bottleneck, np.zeros((2, 3)), [])
    raises(ValueError, "D must hold (birth, death) pairs, an even number of entries, got length 3", ot.diagram_bottleneck, [0.0, 1.0, 2.0], [])
    raises(ValueError, "projections must hold directions of 2 coordinates, got shape (4, 3)", ot.sliced_wasserstein, X, X, projections=np.zeros((4, 3)))
    raises(ValueError, "hists must be a 2-D array of k histograms by n bins, got shape (1, 1, 2)", ot.barycenter, np.zeros((1, 1, 2)), M, [1], reg=1)
    raises(ValueError, "hists must hold histograms of at least one bin, got shape (2, 0)", ot.barycenter, np.zeros((2, 0)), M, [1, 1], reg=1)
    raises(ValueError, "hists must hold whole histograms of n = 2 bins (a positive multiple of 2 entries), got length 0", ot.barycenter, np.zeros((0, 2)), M, [], reg=1)
    raises(ValueError, "weights must have one weight per histogram (2), got length 1", ot.barycenter, np.full((2, 2), 0.5), M, [1], reg=1)
    raises(ValueError, "x must be a 1-D array, got shape (1, 1)", ot.wasserstein_1d, [[1.0]], [1.0])


# ---------------------------------------------------------------- emd_verify's result


def test_emd_verify_result_kinds():
    r = ot.emd([1.0], [1.0], [4.0])
    assert ot.emd_verify([1.0], [1.0], [4.0], r) == ot.EmdVerification(ok=True, reason="")
    as_dict = {"plan": r.plan.tolist(), "cost": r.cost, "u": list(r.u), "v": tuple(r.v)}
    assert ot.emd_verify([1.0], [1.0], [4.0], as_dict).ok

    class Plain:
        plan, cost, u, v = r.plan, r.cost, r.u, r.v

    assert ot.emd_verify([1.0], [1.0], [4.0], Plain()).ok


def test_emd_verify_result_errors():
    r = ot.emd([1.0], [1.0], [4.0])
    raises(TypeError, "result must be an emd result, got None", ot.emd_verify, [1.0], [1.0], [4.0], None)
    raises(TypeError, "result must be an emd result, got int 3", ot.emd_verify, [1.0], [1.0], [4.0], 3)
    raises(TypeError, 'emd_verify: unknown key "Plan" in result (did you mean "plan"?)', ot.emd_verify, [1.0], [1.0], [4.0], {"Plan": [1.0]})
    raises(TypeError, 'emd_verify: unknown key "extra" in result', ot.emd_verify, [1.0], [1.0], [4.0], {"plan": [1.0], "extra": 1})
    raises(TypeError, "result.plan must be an array of numbers, got str 'x'", ot.emd_verify, [1.0], [1.0], [4.0], {"plan": "x", "u": [0.0], "v": [4.0]})
    raises(TypeError, "result.u must be an array of numbers, got None", ot.emd_verify, [1.0], [1.0], [4.0], {"plan": [1.0], "v": [4.0]})
    # the tolerance is checked first, as in npm
    raises(ValueError, "tol must be finite and non-negative, got -1", ot.emd_verify, [1.0], [1.0], [4.0], None, tol=-1)
    assert r.pivots == 0


def test_emd_verify_defects_are_violations():
    r = ot.emd([1.0], [1.0], [4.0])
    d = {"plan": r.plan, "cost": r.cost, "u": r.u, "v": r.v}
    assert ot.emd_verify([1.0], [1.0], [4.0], {**d, "cost": None}) == ot.EmdVerification(False, "reported cost is not a number, got None")
    assert ot.emd_verify([1.0], [1.0], [4.0], {**d, "cost": "4"}) == ot.EmdVerification(False, "reported cost is not a number, got str '4'")
    # a wrong length is found first, as for a non-finite cost
    assert ot.emd_verify([1.0], [1.0], [4.0], {**d, "u": [0, 0], "cost": "4"}).reason == "u: expected length 1, got 2"
    assert ot.emd_verify([1.0], [1.0], [4.0], {**d, "plan": ["1"]}).reason == "plan contains a non-finite entry"
    assert ot.emd_verify([1.0], [1.0], [4.0], {**d, "plan": [None]}).reason == "plan contains a non-finite entry"


# ---------------------------------------------------------------- engine failures and memory


def test_pivot_limit_is_a_runtime_error():
    rng = np.random.default_rng(1)
    a, b = np.full(8, 1 / 8), np.full(9, 1 / 9)
    e = raises(RuntimeError, "the pivot limit (max_pivots 1) was reached before optimality", ot.emd, a, b, rng.random((8, 9)), max_pivots=1)
    assert not isinstance(e, ValueError)


def test_inputs_too_large_for_memory_are_memory_errors():
    # a zero-stride view of 2^58 points: its float64 copy (4 EiB) cannot be held
    huge = np.broadcast_to(np.zeros(2), (2**58, 2))
    with pytest.raises(MemoryError):
        ot.pairwise_cost(huge, X)


def test_no_panic_reaches_python():
    # every refusal is an exception class of this package's contract
    bad = [
        lambda: ot.sinkhorn([], [], [], reg=1),
        lambda: ot.emd([0.0], [0.0], [0.0]),
        lambda: ot.random_directions(2**31, 1),
        lambda: ot.diagram_wasserstein([0, math.inf], [0, -math.inf], order=1),
        lambda: ot.entropic_gromov_wasserstein([], [], [], [], reg=1),
        lambda: ot.barycenter([[1.0]], [], [1.0], reg=1),
        lambda: ot.sliced_wasserstein(X, X, projections=[math.inf, 0]),
    ]
    for f in bad:
        with pytest.raises((ValueError, TypeError, RuntimeError, MemoryError)) as info:
            f()
        assert type(info.value).__name__ != "PanicException"
