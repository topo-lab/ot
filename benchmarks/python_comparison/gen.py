#!/usr/bin/env python3
"""Inputs and case list for the topolab OT vs Python comparison.

Writes data/<name>.bin (raw little-endian float64) and data/manifest.json
(array shapes + every case with its parameters). Both runners read the same
files and the same parameters, so the two sides solve identical problems.
Deterministic: run it again and the bytes are the same.

    python gen.py            # writes ./data
"""
import json
import pathlib

import numpy as np
import ot

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261005)
shapes = {}


def save(name, arr):
    arr = np.ascontiguousarray(arr, dtype="<f8")
    arr.tofile(OUT / f"{name}.bin")
    shapes[name] = list(arr.shape)


def sq_cost(x, y):
    # (x_i − y_j)² summed over coordinates, the same expression as topolab OT's
    # pairwiseCost; both sides read this matrix, so neither computes its own.
    return ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)


def diagram(n):
    b = rng.random(n)
    return np.stack([b, b + rng.exponential(1 / 8, n)], axis=1)


def noisy_copy(d, sigma, replace):
    y = d + rng.uniform(-sigma, sigma, d.shape)
    y[:, 1] = np.maximum(y[:, 1], y[:, 0])
    keep = rng.random(len(d)) >= replace
    return np.concatenate([y[keep], diagram(len(d) - int(keep.sum()))])


# ---------------------------------------------------------------- inputs
for n in (1000, 4000):
    save(f"pc_x_{n}", rng.random((n, 3)))
    save(f"pc_y_{n}", rng.random((n, 3)))
costs = {}
for n in (1024, 2048):
    x, y = rng.random((n, 2)), rng.random((n, 2))
    costs[n] = sq_cost(x, y)
    save(f"C_{n}", costs[n])
for n in (256, 1024):
    x, y = rng.random((n, 2)), rng.random((n, 2)) + np.array([0.25, 0.0])
    save(f"div_x_{n}", x)
    save(f"div_y_{n}", y)
    save(f"div_cxy_{n}", sq_cost(x, y))
    save(f"div_cxx_{n}", sq_cost(x, x))
    save(f"div_cyy_{n}", sq_cost(y, y))
for n in (10_000, 1_000_000):
    u, v = rng.normal(0.0, 1.0, n), rng.normal(0.5, 1.5, n)
    a, b = rng.random(n) + 0.1, rng.random(n) + 0.1
    save(f"w1_u_{n}", u)
    save(f"w1_v_{n}", v)
    save(f"w1_a_{n}", a / a.sum())
    save(f"w1_b_{n}", b / b.sum())
for n, L in ((2048, 500), (20_000, 100)):
    save(f"sl_x_{n}", rng.random((n, 3)))
    save(f"sl_y_{n}", rng.random((n, 3)) + 0.25)
    p = rng.normal(size=(L, 3))
    save(f"sl_proj_{n}", p / np.linalg.norm(p, axis=1, keepdims=True))  # L × d
for n in (256, 512):
    xs = np.linspace(0.0, 1.0, n)
    save(f"bary_cost_{n}", (xs[:, None] - xs[None, :]) ** 2)
    hists = []
    for _ in range(4):
        mu, sd = 0.2 + 0.6 * rng.random(), 0.04 + 0.08 * rng.random()
        h = np.exp(-0.5 * ((xs - mu) / sd) ** 2) + 1e-6
        hists.append(h / h.sum())
    save(f"bary_hists_{n}", np.stack(hists))  # k × n
for n in (128, 256):
    x, y = rng.random((n, 2)), rng.random((n, 3))
    save(f"gw_d1_{n}", np.sqrt(sq_cost(x, x)))
    save(f"gw_d2_{n}", np.sqrt(sq_cost(y, y)))
for n in (200, 1000):
    a = diagram(n)
    save(f"pd_a_{n}", a)
    save(f"pd_b_{n}", noisy_copy(a, 0.003, 0.05))
save("pd_ia_1000", diagram(1000))
save("pd_ib_1000", diagram(1000))
for n in (2048, 8192):
    save(f"gpu_x_{n}", rng.random((n, 2)))
    save(f"gpu_y_{n}", rng.random((n, 2)))
for n in (256, 1024):
    save(f"mm_a_{n}", rng.random((n, n)) - 0.5)
    save(f"mm_b_{n}", rng.random((n, n)) - 0.5)

# Converged potentials (topolab OT convention P = a·b·exp((f+g−C)/ε)) for the
# sinkhornPlan case, so both sides evaluate the same plan from the same input.
for n in (1024, 2048):
    a = np.full(n, 1.0 / n)
    _, log = ot.sinkhorn(a, a, costs[n], 0.01, method="sinkhorn_log", numItermax=100000, stopThr=1e-12, log=True)
    save(f"plan_f_{n}", 0.01 * (np.asarray(log["log_u"]) - np.log(a)))
    save(f"plan_g_{n}", 0.01 * (np.asarray(log["log_v"]) - np.log(a)))

# ---------------------------------------------------------------- cases
# Each case lists the topolab OT variants it times (`ours`), the Python
# counterparts (`py`) and the table rows pairing them. Labels are the exact
# strings both runners and the report use.
SK = ["ot.sinkhorn(method=sinkhorn)", "ot.sinkhorn(method=sinkhorn_stabilized)", "ot.sinkhorn(method=sinkhorn_log)"]
cases = []


def case(fn, cid, size, ours, py, rows=None, **kw):
    rows = rows if rows is not None else [[o, p] for o in ours for p in py] or [[o, None] for o in ours]
    cases.append({"fn": fn, "id": cid, "size": size, "ours": ours, "py": py, "rows": rows, **kw})


for n in (1000, 4000):
    case("pairwiseCost", f"pc_{n}", f"{n}×{n}, d=3", ["pairwiseCost(sqeuclidean)"],
         ["scipy.spatial.distance.cdist(sqeuclidean)", "ot.dist(sqeuclidean)"], n=n)
for n in (1024, 2048):
    for reg in (0.01, 0.05):
        case("sinkhorn", f"sk_{n}_{reg}", f"n={n}, ε={reg}", ["sinkhorn", "sinkhorn + sinkhornPlan"], SK, n=n, reg=reg)
for n in (1024, 2048):
    case("sinkhornPlan", f"plan_{n}", f"n={n}, ε=0.01", ["sinkhornPlan"], ["NumPy a[:,None]*b[None,:]*exp((f[:,None]+g[None,:]-C)/ε)"],
         n=n, reg=0.01)
for n in (256, 1024):
    case("sinkhornDivergence", f"div_{n}", f"n={n}, d=2, ε=0.05",
         ["sinkhornDivergence", "3× pairwiseCost + sinkhornDivergence"],
         ["3× ot.sinkhorn2(method=sinkhorn_stabilized)", "ot.bregman.empirical_sinkhorn_divergence"],
         rows=[["sinkhornDivergence", "3× ot.sinkhorn2(method=sinkhorn_stabilized)"],
               ["3× pairwiseCost + sinkhornDivergence", "ot.bregman.empirical_sinkhorn_divergence"]], n=n, reg=0.05)
for n in (1024, 2048):
    case("emd", f"emd_{n}", f"n={n}, uniform", ["emd"], ["ot.emd2", "scipy.optimize.linear_sum_assignment"], n=n)
    case("emdVerify", f"verify_{n}", f"n={n}", ["emdVerify"], [], n=n)
for n in (10_000, 1_000_000):
    case("wasserstein1d", f"w1_{n}", f"n=m={n:,}, weighted", ["wasserstein1d(p=1)", "wasserstein1d(p=2)"],
         ["scipy.stats.wasserstein_distance", "ot.wasserstein_1d(p=1)", "ot.wasserstein_1d(p=2)"],
         rows=[["wasserstein1d(p=1)", "scipy.stats.wasserstein_distance"], ["wasserstein1d(p=1)", "ot.wasserstein_1d(p=1)"],
               ["wasserstein1d(p=2)", "ot.wasserstein_1d(p=2)"]], n=n)
for n, L in ((2048, 500), (20_000, 100)):
    case("slicedWasserstein", f"sl_{n}", f"n={n:,}, d=3, {L} directions", ["slicedWasserstein"],
         ["ot.sliced_wasserstein_distance"], n=n, L=L)
for L in (500, 100_000):
    case("randomDirections", f"rd_{L}", f"{L:,} directions, d=3", ["randomDirections"], ["ot.sliced.get_random_projections"], L=L)
for n in (1024, 2048):
    case("sinkhornUnbalanced", f"unb_{n}", f"n={n}, ε=0.05, ρ=1", ["sinkhornUnbalanced"],
         ["ot.unbalanced.sinkhorn_unbalanced(method=sinkhorn_stabilized)", "ot.unbalanced.sinkhorn_unbalanced(method=sinkhorn)"],
         n=n, reg=0.05, reg_m=1.0)
for n in (256, 512):
    case("barycenter", f"bary_{n}", f"n={n}, k=4, ε=0.002", ["barycenter"],
         ["ot.bregman.barycenter(method=sinkhorn_log)", "ot.bregman.barycenter(method=sinkhorn)"], n=n, k=4, reg=0.002)
for n in (128, 256):
    case("entropicGromovWasserstein", f"gw_{n}", f"n={n}, ε=0.05", ["entropicGromovWasserstein"], ["ot.gromov.entropic_gromov_wasserstein"],
         n=n, reg=0.05)
PDW = ["gudhi.wasserstein.wasserstein_distance(order=2)", "gudhi.hera.wasserstein_distance(order=2, delta=0.01)",
       "gudhi.hera.wasserstein_distance(order=2, delta=1e-6)", "persim.wasserstein"]
PDB = ["gudhi.bottleneck_distance(e=default)", "gudhi.bottleneck_distance(e=0)", "gudhi.hera.bottleneck_distance(delta=0)",
       "persim.bottleneck"]
for tag, A, B, size in (("200", "pd_a_200", "pd_b_200", "200 vs 200 pts, noisy copy"),
                        ("1000", "pd_a_1000", "pd_b_1000", "1000 vs 1000 pts, noisy copy"),
                        ("i1000", "pd_ia_1000", "pd_ib_1000", "1000 vs 1000 pts, independent")):
    case("diagramWasserstein", f"pdw_{tag}", size, ["diagramWasserstein(order=2)", "diagramWasserstein(order=1)"], PDW,
         rows=[["diagramWasserstein(order=2)", p] for p in PDW[:3]] + [["diagramWasserstein(order=1)", PDW[3]]], a=A, b=B)
    case("diagramBottleneck", f"pdb_{tag}", size, ["diagramBottleneck"], PDB, a=A, b=B)
for n in (2048, 8192):
    # The ot.dist entry times POT's cost matrix on the GPU; it is reported in the
    # notes, not paired in the table (POT's Sinkhorn is timed on a prebuilt M).
    gpu_py = ["ot.sinkhorn(method=sinkhorn_log) torch MPS f32", "ot.sinkhorn(method=sinkhorn_stabilized) torch MPS f32"]
    case("GpuSinkhorn.solve", f"gpu_{n}", f"n={n}, d=2, ε=0.01, f32", ["GpuSinkhorn.solve"],
         gpu_py + ["ot.dist(sqeuclidean) torch MPS f32"], rows=[["GpuSinkhorn.solve", p] for p in gpu_py], n=n, reg=0.01, gpu=True)
for n in (256, 1024):
    case("GpuMatmul.multiply", f"mm_{n}", f"{n}×{n}·{n}×{n}", ["GpuMatmul.multiply"],
         ["numpy.matmul (f64)", "torch.matmul MPS f32 (device tensors)", "torch.matmul MPS f32 (host arrays in and out)"],
         n=n, gpu=True)
case("initOt", "load", "cold start", ["initOt (fresh node process, import + init)"], ["import ot (fresh python process)"])

# ---------------------------------------------------------------- protocol
# Matched accuracy for the iterative solvers. Each side's stopping parameter is
# the loosest value on its grid whose result meets `target` in `measure`,
# computed in float64 by common.py from what the library returned
# (calibrate.py). `reference_tol` is the topolab OT tolerance of the reference
# solution that the *_ref measures compare to.
def grid(hi, lo):
    """1–3 steps from hi down to lo: 1e-3, 3e-4, 1e-4, ..."""
    out, k = [], int(round(-np.log10(hi)))
    while True:
        for v in (10.0 ** -k, 3 * 10.0 ** -(k + 1)):
            if v < lo * 0.99:
                return out
            out.append(float(f"{v:.0e}"))
        k += 1


protocol = {
    "calibration": {
        "sinkhorn": {"measure": "marg_l1", "target": 1e-6, "ours": grid(1e-4, 1e-7), "py": grid(1e-4, 1e-10)},
        "sinkhornDivergence": {"measure": "div_rel", "target": 1e-6, "ours": grid(1e-3, 1e-9), "py": grid(1e-3, 1e-11)},
        "sinkhornUnbalanced": {"measure": "plan_l1_ref", "target": 1e-6, "ours": grid(1e-3, 1e-10), "py": grid(1e-3, 1e-12)},
        "barycenter": {"measure": "bary_l1_ref", "target": 1e-6, "ours": grid(1e-3, 1e-11), "py": grid(1e-3, 1e-12)},
        "entropicGromovWasserstein": {"measure": "plan_l1_ref", "target": 1e-6, "ours": grid(1e-3, 1e-10), "py": grid(1e-3, 1e-10)},
        "GpuSinkhorn.solve": {"measure": "marg_l1", "target": 1e-4, "ours": grid(1e-2, 1e-5), "py": grid(1e-3, 1e-7)},
    },
    "reference_tol": {"sinkhornDivergence": 1e-12, "sinkhornUnbalanced": 1e-13, "barycenter": 1e-14,
                      "entropicGromovWasserstein": 1e-12, "GpuSinkhorn.solve": 1e-10},
}

(OUT / "manifest.json").write_text(json.dumps({"shapes": shapes, "cases": cases, "protocol": protocol}, indent=1, ensure_ascii=False))
print(f"wrote {len(shapes)} arrays and {len(cases)} cases to {OUT}")
