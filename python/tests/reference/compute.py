"""Computes the references of tests/test_references.py with POT and GUDHI.

Run by the interpreter that ``OT_REFERENCE_PYTHON`` names, as
``python -I compute.py < problems.json > answers.json``: a list of problems in,
the list of their answers out, with the library calls of the npm package's
fixture generators (scripts/gen_fixtures.py, scripts/generate_experimental_oracles.py).
"""

import json
import sys

import numpy as np
import ot
import gudhi
import gudhi.wasserstein


def arr(v):
    return np.asarray(v, dtype=np.float64)


def answer(p):
    k = p["kind"]
    if k == "emd":
        return {"cost": float(ot.emd2(arr(p["a"]), arr(p["b"]), arr(p["M"]), numItermax=1000000))}
    if k == "sinkhorn":
        G = ot.sinkhorn(arr(p["a"]), arr(p["b"]), arr(p["M"]), p["reg"], method="sinkhorn_log", numItermax=100000, stopThr=1e-12)
        return {"plan": G.tolist(), "cost": float(np.sum(G * arr(p["M"])))}
    if k == "divergence":
        kw = dict(method="sinkhorn_log", numItermax=100000, stopThr=1e-12)
        a, b = arr(p["a"]), arr(p["b"])
        xy = float(ot.sinkhorn2(a, b, arr(p["MXY"]), p["reg"], **kw))
        xx = float(ot.sinkhorn2(a, a, arr(p["MXX"]), p["reg"], **kw))
        yy = float(ot.sinkhorn2(b, b, arr(p["MYY"]), p["reg"], **kw))
        return {"cost_xy": xy, "cost_xx": xx, "cost_yy": yy, "divergence": xy - 0.5 * (xx + yy)}
    if k == "unbalanced":
        G = ot.unbalanced.sinkhorn_unbalanced(arr(p["a"]), arr(p["b"]), arr(p["M"]), p["reg"], p["reg_m"],
                                              method="sinkhorn_stabilized", numItermax=100000, stopThr=1e-12)
        return {"plan": G.tolist(), "cost": float(np.sum(G * arr(p["M"])))}
    if k == "wasserstein_1d":
        return {"value": float(ot.wasserstein_1d(arr(p["x"]), arr(p["y"]), arr(p["a"]), arr(p["b"]), p=p["p"]))}
    if k == "sliced":
        P = arr(p["projections"]).T  # POT takes the directions as columns
        return {"value": float(ot.sliced_wasserstein_distance(arr(p["x"]), arr(p["y"]), arr(p["a"]), arr(p["b"]), projections=P, p=p["p"]))}
    if k == "barycenter":
        A = arr(p["hists"]).T  # POT takes the histograms as columns
        bar = ot.bregman.barycenter(A, arr(p["M"]), p["reg"], weights=arr(p["weights"]), method="sinkhorn_log", numItermax=100000, stopThr=1e-12)
        return {"barycenter": bar.tolist()}
    if k == "gromov":
        c, w = arr(p["C"]), arr(p["w"])
        plan = ot.gromov.entropic_gromov_wasserstein(c, c, w, w, epsilon=p["reg"], G0=arr(p["initial"]), max_iter=10000, tol=1e-12,
                                                     numItermax=100000, stopThr=1e-13)
        terms = ot.gromov.init_matrix(c, c, w, w, "square_loss")
        return {"plan": plan.tolist(), "cost": float(ot.gromov.gwloss(*terms, plan))}
    if k == "diagrams":
        X, Y = arr(p["D"]).reshape(-1, 2), arr(p["E"]).reshape(-1, 2)
        w = {f"{q},{ip}": float(gudhi.wasserstein.wasserstein_distance(X, Y, order=q, internal_p=ip)) for q, ip in p["grid"]}
        return {"wasserstein": w, "bottleneck": float(gudhi.bottleneck_distance(X, Y, e=0))}
    raise ValueError(k)


problems = json.load(sys.stdin)
json.dump({"versions": {"pot": ot.__version__, "gudhi": gudhi.__version__, "numpy": np.__version__},
           "answers": [answer(p) for p in problems]}, sys.stdout)
