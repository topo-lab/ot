"""Independent feasibility and stationary-gradient diagnostics, never an oracle replacement."""
from fractions import Fraction
import json
import os
from pathlib import Path
import warnings

for backend in ("PYTORCH", "JAX", "CUPY", "TENSORFLOW"):
    os.environ[f"POT_BACKEND_DISABLE_{backend}"] = "1"
import numpy as np
import ot

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parents[3] / "packages/ot-wasm/test/fixtures/upstream"
differences = json.loads((HERE / "comparison.json").read_text())
diagnostics = {}


def exact_l1(plan, a, b):
    n, m = len(a), len(b)
    P = [[Fraction(float(plan[i*m+j])) for j in range(m)] for i in range(n)]
    rows = sum(abs(sum(row)-Fraction(float(a[i]))) for i, row in enumerate(P))
    columns = sum(abs(sum(P[i][j] for i in range(n))-Fraction(float(b[j]))) for j in range(m))
    return dict(row_l1=float(rows), column_l1=float(columns),
                total_l1=float(rows+columns),
                exact_total_l1=f"{(rows+columns).numerator}/{(rows+columns).denominator}")


def gradient(bar, p):
    n = p["n"]
    M = np.array(p["M"]).reshape(n, n)
    A = np.array(p["hists"]).reshape(-1, n)
    q = np.array(bar)
    q /= q.sum()
    g = np.zeros(n)
    residuals = []
    for weight, a in zip(p["weights"], A):
        a = a / a.sum()
        plan, log = ot.sinkhorn(a, q, M, p["reg"], method="sinkhorn_log",
                                stopThr=1e-13, numItermax=100000, log=True)
        g += weight * p["reg"] * log["log_v"]
        residuals.append(float(abs(plan.sum(1)-a).sum()+abs(plan.sum(0)-q).sum()))
    plan, log = ot.sinkhorn(q, q, M, p["reg"], method="sinkhorn_log",
                            stopThr=1e-13, numItermax=100000, log=True)
    g -= .5 * p["reg"] * (log["log_u"] + log["log_v"])
    residuals.append(float(abs(plan.sum(1)-q).sum()+abs(plan.sum(0)-q).sum()))
    return dict(gradient_span=float(np.ptp(g)), gradient_weighted_rms=float(np.sqrt(np.sum(q*(g-np.sum(q*g))**2))),
                inner_marginal_l1=max(residuals),
                probability_normalization=float(sum(Fraction(float(v)) for v in bar)-1))


for difference in differences:
    package, id = difference["package"], difference["id"]
    c = json.loads((FIXTURES / package / f"{id}.json").read_text())
    if c["kind"] == "unbalanced" or package == "ott":
        continue
    p, expected, ours = c["input"], c["expected"], difference.get("ours")
    if not ours:
        continue
    if c["kind"] in ("sinkhorn", "gromov"):
        diagnostics[id] = {
            "upstream": exact_l1(expected["plan"], p["a"], p["b"]),
            "ours": exact_l1(ours["plan"], p["a"], p["b"]),
            "upstream_cost": expected["cost"], "our_cost": ours["cost"],
        }
    elif c["kind"] == "debiased":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            diagnostics[id] = dict(upstream=gradient(expected["barycenter"], p), ours=gradient(ours["barycenter"], p))
    print(id, diagnostics.get(id), flush=True)
(HERE / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2)+"\n")
