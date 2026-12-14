"""Boundary cases for conversion between Python objects and numeric arrays."""
import numpy as np
import pytest

import topolab_ot as ot


def test_seeds_outside_float_range_cannot_wrap_to_valid_directions():
    for seed in (10**400, -(10**400)):
        # A conversion can overflow before the safe-integer check runs.
        with pytest.raises((OverflowError, ValueError)):
            ot.random_directions(1, 1, seed=seed)
    np.testing.assert_array_equal(ot.random_directions(1, 1, seed=0) ** 2, [[1.0]])


def test_numeric_text_is_not_a_transport_certificate():
    claim = dict(cost=1.0, u=[1.0], v=[0.0], plan=np.array([[1.0]]))
    assert ot.emd_verify([1], [1], [[1]], claim).ok
    claim["plan"] = np.array([["1.0"]])
    verdict = ot.emd_verify([1], [1], [[1]], claim)
    assert not verdict.ok
    assert "plan" in verdict.reason and "non-finite" in verdict.reason


def test_flat_histogram_is_a_single_distribution():
    h = np.array([0.25, 0.75])
    cost = [[0.0, 1.0], [1.0, 0.0]]
    flat = ot.barycenter(h, cost, [1.0], reg=0.3)
    row = ot.barycenter(h[None, :], cost, [1.0], reg=0.3)
    assert flat.converged and row.converged
    np.testing.assert_array_equal(flat.barycenter, row.barycenter)
    assert flat.barycenter.sum() == pytest.approx(1.0)
