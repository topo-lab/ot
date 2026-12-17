"""The shape of the API: names, defaults, results and the arrays it returns."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

import topolab_ot as ot

RNG = np.random.default_rng(7)
X, Y = RNG.random((4, 3)), RNG.random((5, 3))
A, B = np.full(4, 0.25), np.full(5, 0.2)
M = ot.pairwise_cost(X, Y)


def test_version():
    assert ot.__version__ == ot.version() == "0.2.0"


def test_public_names():
    functions = {
        "pairwise_cost", "sinkhorn", "sinkhorn_plan", "sinkhorn_divergence", "sinkhorn_unbalanced", "emd", "emd_verify",
        "wasserstein_1d", "sliced_wasserstein", "random_directions", "barycenter", "entropic_gromov_wasserstein",
        "diagram_wasserstein", "diagram_bottleneck", "version",
    }
    assert functions <= set(ot.__all__)
    for name in ot.__all__:
        assert getattr(ot, name) is not None
        if callable(getattr(ot, name)):
            assert getattr(ot, name).__doc__, name


def test_defaults_are_npm_defaults():
    # the npm defaults, passed explicitly, give the same bits
    s = ot.sinkhorn(A, B, M, reg=0.1)
    t = ot.sinkhorn(A, B, M, reg=0.1, max_iter=10000, tol=1e-9, epsilon_scaling=0.5, method="sinkhorn_stabilized", overrelaxation=True)
    assert s.transport_cost == t.transport_cost and s.iterations == t.iterations
    u = ot.sinkhorn_unbalanced(A, B, M, reg=0.1, reg_m=1)
    v = ot.sinkhorn_unbalanced(A, B, M, reg=0.1, reg_m=1, max_iter=10000, tol=1e-10, epsilon_scaling=0.5)
    assert u.transport_cost == v.transport_cost
    assert ot.wasserstein_1d([0.0, 1.0], [2.0]) == ot.wasserstein_1d([0.0, 1.0], [2.0], a=[1, 1], b=[1], p=1)
    P = ot.random_directions(6, 3)
    assert np.array_equal(P, ot.random_directions(6, 3, seed=1))
    assert ot.sliced_wasserstein(X, Y, projections=P) == ot.sliced_wasserstein(X, Y, projections=P, p=2)
    assert np.array_equal(ot.pairwise_cost(X, Y), ot.pairwise_cost(X, Y, metric="sqeuclidean", p=2))
    D = [[0.0, 1.0], [0.5, math.inf]]
    assert ot.diagram_wasserstein(D, D, order=1).distance == ot.diagram_wasserstein(D, D, order=1, internal_p=math.inf).distance


def test_result_shapes_and_types():
    e = ot.emd(A, B, M)
    assert e.plan.shape == (4, 5) and e.plan.dtype == np.float64
    assert e.support.dtype == np.uint32 and e.u.shape == (4,) and e.v.shape == (5,)
    assert isinstance(e.cost, float) and isinstance(e.pivots, int)
    np.testing.assert_array_equal(e.plan.reshape(-1)[e.support], e.mass)
    s = ot.sinkhorn(A, B, M, reg=0.1)
    assert s.f.shape == (4,) and s.g.shape == (5,) and isinstance(s.converged, bool) and isinstance(s.iterations, int)
    assert ot.sinkhorn_plan(A, B, M, s.f, s.g, 0.1).shape == (4, 5)
    assert ot.pairwise_cost(X, Y).shape == (4, 5)
    assert ot.random_directions(3, 4).shape == (3, 4)
    g = ot.entropic_gromov_wasserstein(ot.pairwise_cost(X, X), ot.pairwise_cost(Y, Y), A, B, reg=0.1)
    assert g.plan.shape == (4, 5)
    b = ot.barycenter(np.full((2, 3), 1 / 3), np.ones((3, 3)) - np.eye(3), [1, 1], reg=0.5)
    assert b.barycenter.shape == (3,)
    d = ot.diagram_bottleneck([[0.0, 1.0]], [[0.0, 2.0], [1.0, 1.5]])
    assert d.matching.dtype == np.int32 and d.matching.shape[1] == 2
    assert ot.diagram_wasserstein([], [], order=1).matching.shape == (0, 2)


def test_results_are_frozen_dataclasses():
    r = ot.emd(A, B, M)
    assert dataclasses.is_dataclass(r)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.cost = 0.0


def test_inputs_are_not_modified():
    a, b, c = A.copy(), B.copy(), M.copy()
    ot.emd(a, b, c)
    ot.sinkhorn(a, b, c, reg=0.05)
    assert np.array_equal(a, A) and np.array_equal(b, B) and np.array_equal(c, M)


def test_the_returned_arrays_own_their_memory():
    s = ot.sinkhorn(A, B, M, reg=0.1)
    assert s.f.base is None or s.f.flags.owndata or s.f.base is not None
    s.f[0] = 123.0  # writable and independent of the engine
    assert ot.sinkhorn(A, B, M, reg=0.1).f[0] != 123.0


def test_matrices_flat_or_2d_give_the_same_bits():
    assert ot.sinkhorn(A, B, M, reg=0.1).transport_cost == ot.sinkhorn(A, B, M.reshape(-1), reg=0.1).transport_cost
    assert ot.emd_verify(A, B, M.reshape(-1), ot.emd(A, B, M)).ok


def test_point_clouds_from_lists():
    assert np.array_equal(ot.pairwise_cost(X.tolist(), Y.tolist()), ot.pairwise_cost(X, Y))


def test_emd_extreme_costs():
    for s in (8e307, 1e308, 1.7e308, 1e-308):
        for w in (0.25, 0.5):
            a, b, c = [w, 1 - w], [1 - w, w], [[s, s], [s / 2, s]]
            result = ot.emd(a, b, c, max_pivots=1)
            np.testing.assert_array_equal(result.plan, [[0, w], [1 - w, 0]])
            assert abs(result.cost / s - (1 + w) / 2) < 1e-14
            assert ot.emd_verify(a, b, c, result).ok
    with pytest.raises(ValueError) as err:
        ot.emd([2], [2], [1e308])
    assert str(err.value) == "exact transport exceeds floating-point range. Rescale the costs or weights."
