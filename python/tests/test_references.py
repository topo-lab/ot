"""Independent references: POT and GUDHI, at the tolerances of the npm package's own comparisons.

The references run in another interpreter, the one ``OT_REFERENCE_PYTHON``
names (with POT and GUDHI installed); without it these tests are skipped. They
are not part of the required set: the oracle tests against the npm package are.
The library calls are those of the npm package's fixture generators, and the
bounds those of its tests (``crates/ot-core/tests/oracle.rs``,
``packages/ot-wasm/test/fixtures.test.mjs``, ``experimental_oracles.test.mjs``).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import topolab_ot as ot

REFERENCE = os.environ.get("OT_REFERENCE_PYTHON")
pytestmark = pytest.mark.skipif(not REFERENCE, reason="OT_REFERENCE_PYTHON is not set")
SCRIPT = Path(__file__).resolve().parent / "reference" / "compute.py"


def simplex(rng, n):
    w = rng.random(n) + 0.1
    return w / w.sum()


def problems():
    """The problems, each with the function computing our answer."""
    rng = np.random.default_rng(20261129)
    out = []

    for n, m in [(5, 7), (10, 10), (20, 15), (12, 30)]:
        X, Y = rng.random((n, 2)), rng.random((m, 2))
        a, b = simplex(rng, n), simplex(rng, m)
        M = ot.pairwise_cost(X, Y)
        out.append(({"kind": "emd", "a": a, "b": b, "M": M}, lambda p: {"cost": ot.emd(p["a"], p["b"], p["M"]).cost}))
        for reg in (0.05, 0.5):
            for method in ("sinkhorn_stabilized", "sinkhorn_knopp"):
                def ours(p, method=method):
                    r = ot.sinkhorn(p["a"], p["b"], p["M"], reg=p["reg"], tol=1e-12, max_iter=100000, method=method)
                    assert r.converged
                    return {"plan": ot.sinkhorn_plan(p["a"], p["b"], p["M"], r.f, r.g, p["reg"]), "cost": r.transport_cost}
                out.append(({"kind": "sinkhorn", "a": a, "b": b, "M": M, "reg": reg}, ours))
        for reg_m in (0.5, 5.0):
            def unb(p):
                r = ot.sinkhorn_unbalanced(p["a"], p["b"], p["M"], reg=p["reg"], reg_m=p["reg_m"], tol=1e-12, max_iter=100000)
                assert r.converged
                return {"plan": ot.sinkhorn_plan(p["a"], p["b"], p["M"], r.f, r.g, p["reg"]), "cost": r.transport_cost}
            out.append(({"kind": "unbalanced", "a": a, "b": 1.5 * b, "M": M, "reg": 0.1, "reg_m": reg_m}, unb))
        def div(p):
            r = ot.sinkhorn_divergence(p["a"], p["b"], p["MXY"], p["MXX"], p["MYY"], reg=p["reg"], tol=1e-12, max_iter=100000)
            assert r.converged
            return {"cost_xy": r.cost_xy, "cost_xx": r.cost_xx, "cost_yy": r.cost_yy, "divergence": r.divergence}
        out.append(({"kind": "divergence", "a": a, "b": b, "MXY": M, "MXX": ot.pairwise_cost(X, X), "MYY": ot.pairwise_cost(Y, Y), "reg": 0.1}, div))

    # assignment: uniform square problems take the shortest-augmenting-path route
    X, Y = rng.random((40, 2)), rng.random((40, 2))
    w = np.full(40, 1 / 40)
    out.append(({"kind": "emd", "a": w, "b": w, "M": ot.pairwise_cost(X, Y, metric="euclidean")}, lambda p: {"cost": ot.emd(p["a"], p["b"], p["M"]).cost}))

    for n, m in [(9, 12), (30, 30)]:
        x, y = rng.normal(size=n), rng.normal(1, 2, size=m)
        a, b = simplex(rng, n), simplex(rng, m)
        for p in (1, 1.5, 2, 3):
            out.append(({"kind": "wasserstein_1d", "x": x, "y": y, "a": a, "b": b, "p": p},
                        lambda q: {"value": ot.wasserstein_1d(q["x"], q["y"], a=q["a"], b=q["b"], p=q["p"])}))
    for n, m, d, L, p in [(20, 25, 2, 8, 2), (40, 40, 3, 16, 2), (30, 20, 4, 10, 1)]:
        X, Y = rng.random((n, d)), rng.random((m, d))
        out.append(({"kind": "sliced", "x": X, "y": Y, "a": simplex(rng, n), "b": simplex(rng, m), "projections": ot.random_directions(L, d, seed=L), "p": p},
                    lambda q: {"value": ot.sliced_wasserstein(q["x"], q["y"], projections=q["projections"], a=q["a"], b=q["b"], p=q["p"])}))

    for k, n in [(2, 5), (3, 8)]:
        s = np.linspace(0, 1, n)[:, None]
        M = ot.pairwise_cost(s, s)
        hists = np.stack([simplex(rng, n) for _ in range(k)])
        out.append(({"kind": "barycenter", "hists": hists, "M": M, "weights": simplex(rng, k), "reg": 0.05},
                    lambda q: {"barycenter": ot.barycenter(q["hists"], q["M"], q["weights"], reg=q["reg"], tol=1e-12, max_iter=100000).barycenter}))

    for n in (2, 3):
        x = np.linspace(0, 1, n)
        C = np.abs(x[:, None] - x[None, :])
        w = np.full(n, 1 / n)
        for reg in (0.05, 0.2):
            for initial in (np.outer(w, w), np.diag(w), np.fliplr(np.diag(w))):
                def gw(q):
                    r = ot.entropic_gromov_wasserstein(q["C"], q["C"], q["w"], q["w"], reg=q["reg"], tol=1e-12, max_iter=10000, inner_max_iter=5000, initial_plan=q["initial"])
                    assert r.converged
                    return {"plan": r.plan, "cost": r.cost}
                out.append(({"kind": "gromov", "C": C, "w": w, "reg": reg, "initial": initial}, gw))

    grid = [(q, ip) for q in (1, 2, 3) for ip in (1, 2, math.inf)]
    for k, l, e in [(5, 7, 0), (12, 9, 1), (30, 30, 2)]:
        def dgm(count, ess):
            b = rng.random(count) * 4
            pts = np.stack([b, b + rng.random(count) * 3], axis=1)
            return np.concatenate([pts, np.stack([rng.random(ess) * 4, np.full(ess, math.inf)], axis=1)])
        def diagrams(q):
            return {"wasserstein": {f"{o},{ip}": ot.diagram_wasserstein(q["D"], q["E"], order=o, internal_p=ip).distance for o, ip in q["grid"]},
                    "bottleneck": ot.diagram_bottleneck(q["D"], q["E"]).distance}
        out.append(({"kind": "diagrams", "D": dgm(k, e), "E": dgm(l, e), "grid": grid}, diagrams))
    return out


PROBLEMS = problems()
# |ours - reference| <= bound (absolute), or relative where noted, as the npm tests bound them
BOUNDS = {
    "emd": ("rel", 1e-9), "sinkhorn": ("abs", 1e-8), "divergence": ("abs", 1e-8), "unbalanced": ("abs", 1e-7),
    "wasserstein_1d": ("abs", 1e-10), "sliced": ("abs", 1e-10), "barycenter": ("abs", 1e-7), "gromov": ("abs", 1e-8),
    "diagrams": ("rel", 1e-12),
}


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


@pytest.fixture(scope="module")
def answers():
    payload = json.dumps([{k: plain(v) for k, v in p.items()} for p, _ in PROBLEMS])
    done = subprocess.run([REFERENCE, "-I", str(SCRIPT)], input=payload, capture_output=True, text=True, check=True)
    result = json.loads(done.stdout)
    print("references:", result["versions"])
    return result["answers"]


def check(kind, name, got, want):
    how, bound = BOUNDS[kind]
    g, w = np.asarray(got, dtype=np.float64).reshape(-1), np.asarray(want, dtype=np.float64).reshape(-1)
    assert g.shape == w.shape, name
    for x, y in zip(g, w):
        if math.isinf(y) or math.isinf(x):
            assert x == y, name
            continue
        scale = max(1.0, abs(y)) if how == "rel" else 1.0
        assert abs(x - y) <= bound * scale, f"{name}: {x!r} vs {y!r}"


@pytest.mark.parametrize("index", range(len(PROBLEMS)), ids=[f"{i}-{p['kind']}" for i, (p, _) in enumerate(PROBLEMS)])
def test_reference(index, answers):
    problem, ours = PROBLEMS[index]
    got, want = ours(problem), answers[index]
    for key, value in want.items():
        if isinstance(value, dict):
            for k, v in value.items():
                check(problem["kind"], f"{key}[{k}]", got[key][k], v)
        else:
            check(problem["kind"], key, got[key], value)
