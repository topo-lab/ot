"""Closed-form transport checks against the installed package."""
import itertools
import math

import pytest
import topolab_ot as ot


@pytest.mark.parametrize("p", [1, 2, 3])
def test_split_atom_preserves_measure(p):
    x, y = [0, 1e8, 0, 0], [0, 1e8]
    weights = dict(a=[1, 2, 1, 1], b=[3, 2], p=p)
    assert ot.wasserstein_1d(x, y, **weights) == 0
    assert ot.sliced_wasserstein([[v] for v in x], [[v] for v in y],
                                projections=[[1]], **weights) == 0


@pytest.mark.parametrize("q,opts", [
    (0.40001, dict(tol=1e-4)),
    (0.4000000004, {}),
    (0.40001, dict(max_iter=1, inner_max_iter=1)),
])
def test_gw_cost_at_returned_plan(q, opts):
    d = [[0, 1], [1, 0]]
    r = ot.entropic_gromov_wasserstein(d, d, [0.4, 0.6], [q, 1-q], reg=0.05, **opts)
    assert r.plan.shape == (2, 2)
    expected = math.fsum((d[i][k] - d[j][l])**2 * r.plan[i, j] * r.plan[k, l]
                         for i, j, k, l in itertools.product(range(2), repeat=4))
    assert r.cost >= 0 and abs(r.cost - expected) < 1e-14


@pytest.mark.parametrize("mass", [1, 1e-300, 1e-315, math.ulp(0.)])
def test_certificate_under_rescaling(mass):
    a, b = [mass], [2*mass]
    r = ot.emd(a, a, [[1]])
    assert r.plan.shape == (1, 1) and r.plan[0, 0] == mass
    assert ot.emd_verify(a, a, [[1]], r).ok
    with pytest.raises(ValueError, match="mass"):
        ot.emd(a, b, [[1]])
    with pytest.raises(ValueError, match="mass"):
        ot.emd_verify(a, b, [[1]], r, tol=10)


@pytest.mark.parametrize("s", [1, 1e-154, 1e-160, 1e-200, 1e200])
def test_euclidean_matches_scaled_norm(s):
    for metric in ["euclidean", "minkowski"]:
        c = ot.pairwise_cost([[0, 0]], [[s, 0], [3*s, 4*s]], metric=metric)
        assert c.shape == (1, 2) and c[0, 0] == s
        assert math.isclose(c[0, 1], math.hypot(3*s, 4*s), rel_tol=1e-15)
