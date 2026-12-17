#!/usr/bin/env python3
"""Inputs and case list for the size sweep of the topolab OT vs Python comparison.

The same functions, counterparts, labels and protocol as gen.py, each at six
or more roughly log-spaced sizes, from 8 (where the fixed cost of a call
dominates) up to the sizes of gen.py or beyond. Writes data_sweep/<name>.bin
and data_sweep/manifest.json; the runners read them with OTB_SET=sweep
(run_sweep.sh). Deterministic: run it again and the bytes are the same.

    python gen_sweep.py            # writes ./data_sweep
"""
import json
import pathlib

import numpy as np
import ot

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "data_sweep"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261006)
shapes = {}

# Sizes per function: n (points or bins), n = m for the pair problems.
SIZES = {
    "pairwiseCost": [8, 32, 128, 512, 2048, 4096],
    "sinkhorn": [8, 32, 128, 512, 1024, 2048],
    "sinkhornPlan": [8, 32, 128, 512, 2048, 4096],
    "sinkhornDivergence": [8, 32, 128, 256, 512, 1024, 2048],
    "emd": [8, 32, 128, 512, 1024, 2048, 4096],
    "wasserstein1d": [8, 64, 512, 4096, 32768, 262144, 1048576],
    "slicedWasserstein": [8, 64, 512, 4096, 32768, 131072],
    "randomDirections": [8, 64, 512, 4096, 32768, 262144],
    "sinkhornUnbalanced": [8, 32, 128, 512, 1024, 2048],
    "barycenter": [8, 32, 64, 128, 256, 512, 1024],
    "entropicGromovWasserstein": [8, 16, 32, 64, 128, 256, 512],
    "diagramWasserstein": [8, 32, 128, 512, 1024, 2048],
    "diagramBottleneck": [8, 32, 128, 512, 1024, 2048],
    "GpuSinkhorn.solve": [8, 32, 128, 512, 2048, 8192],
    "GpuMatmul.multiply": [8, 32, 128, 256, 512, 1024, 2048, 4096],
}
# 256 and 4096 were added to the GpuMatmul sizes later; their inputs are drawn after the others,
# so every array of the earlier sweep keeps its bytes.
MM_DRAW_ORDER = [8, 32, 128, 512, 1024, 2048, 256, 4096]
SLICED_L = 100  # directions for slicedWasserstein at every size


def save(name, arr):
    arr = np.ascontiguousarray(arr, dtype="<f8")
    arr.tofile(OUT / f"{name}.bin")
    shapes[name] = list(arr.shape)


def sq_cost(x, y):
    # (x_i − y_j)² summed over coordinates, as in gen.py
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
for n in SIZES["pairwiseCost"]:
    save(f"pc_x_{n}", rng.random((n, 3)))
    save(f"pc_y_{n}", rng.random((n, 3)))
costs = {}
for n in sorted(set(SIZES["sinkhorn"] + SIZES["sinkhornPlan"] + SIZES["emd"] + SIZES["sinkhornUnbalanced"])):
    x, y = rng.random((n, 2)), rng.random((n, 2))
    costs[n] = sq_cost(x, y)
    save(f"C_{n}", costs[n])
for n in SIZES["sinkhornDivergence"]:
    x, y = rng.random((n, 2)), rng.random((n, 2)) + np.array([0.25, 0.0])
    save(f"div_x_{n}", x)
    save(f"div_y_{n}", y)
    save(f"div_cxy_{n}", sq_cost(x, y))
    save(f"div_cxx_{n}", sq_cost(x, x))
    save(f"div_cyy_{n}", sq_cost(y, y))
for n in SIZES["wasserstein1d"]:
    u, v = rng.normal(0.0, 1.0, n), rng.normal(0.5, 1.5, n)
    a, b = rng.random(n) + 0.1, rng.random(n) + 0.1
    save(f"w1_u_{n}", u)
    save(f"w1_v_{n}", v)
    save(f"w1_a_{n}", a / a.sum())
    save(f"w1_b_{n}", b / b.sum())
for n in SIZES["slicedWasserstein"]:
    save(f"sl_x_{n}", rng.random((n, 3)))
    save(f"sl_y_{n}", rng.random((n, 3)) + 0.25)
    p = rng.normal(size=(SLICED_L, 3))
    save(f"sl_proj_{n}", p / np.linalg.norm(p, axis=1, keepdims=True))  # L × d
for n in SIZES["barycenter"]:
    xs = np.linspace(0.0, 1.0, n)
    save(f"bary_cost_{n}", (xs[:, None] - xs[None, :]) ** 2)
    hists = []
    for _ in range(4):
        mu, sd = 0.2 + 0.6 * rng.random(), 0.04 + 0.08 * rng.random()
        h = np.exp(-0.5 * ((xs - mu) / sd) ** 2) + 1e-6
        hists.append(h / h.sum())
    save(f"bary_hists_{n}", np.stack(hists))  # k × n
for n in SIZES["entropicGromovWasserstein"]:
    x, y = rng.random((n, 2)), rng.random((n, 3))
    save(f"gw_d1_{n}", np.sqrt(sq_cost(x, x)))
    save(f"gw_d2_{n}", np.sqrt(sq_cost(y, y)))
for n in SIZES["diagramWasserstein"]:
    a = diagram(n)
    save(f"pd_a_{n}", a)
    save(f"pd_b_{n}", noisy_copy(a, 0.003, 0.05))
for n in SIZES["GpuSinkhorn.solve"]:
    save(f"gpu_x_{n}", rng.random((n, 2)))
    save(f"gpu_y_{n}", rng.random((n, 2)))
for n in MM_DRAW_ORDER:
    save(f"mm_a_{n}", rng.random((n, n)) - 0.5)
    save(f"mm_b_{n}", rng.random((n, n)) - 0.5)
# Potentials (P = a·b·exp((f+g−C)/ε)) for sinkhornPlan, from POT's plain
# Sinkhorn (P = diag(u) K diag(v), so f = ε (log u − log a)): any converged
# pair serves, both sides evaluate the same plan from the same input.
for n in SIZES["sinkhornPlan"]:
    a = np.full(n, 1.0 / n)
    _, log = ot.sinkhorn(a, a, costs[n], 0.01, method="sinkhorn", numItermax=10000, stopThr=1e-6, log=True)
    save(f"plan_f_{n}", 0.01 * (np.log(log["u"]) - np.log(a)))
    save(f"plan_g_{n}", 0.01 * (np.log(log["v"]) - np.log(a)))

# ---------------------------------------------------------------- cases
SK = ["ot.sinkhorn(method=sinkhorn)", "ot.sinkhorn(method=sinkhorn_stabilized)", "ot.sinkhorn(method=sinkhorn_log)"]
cases = []


def case(fn, cid, size, ours, py, rows=None, **kw):
    rows = rows if rows is not None else [[o, p] for o in ours for p in py] or [[o, None] for o in ours]
    cases.append({"fn": fn, "id": cid, "size": size, "ours": ours, "py": py, "rows": rows, **kw})


for n in SIZES["pairwiseCost"]:
    case("pairwiseCost", f"pc_{n}", f"{n}×{n}, d=3", ["pairwiseCost(sqeuclidean)"],
         ["scipy.spatial.distance.cdist(sqeuclidean)", "ot.dist(sqeuclidean)"], n=n)
for reg in (0.01, 0.05):
    for n in SIZES["sinkhorn"]:
        case("sinkhorn", f"sk{reg}_{n}", f"n={n}, ε={reg}", ["sinkhorn", "sinkhorn + sinkhornPlan"], SK, n=n, reg=reg,
             series=f"ε={reg}")
for n in SIZES["sinkhornPlan"]:
    case("sinkhornPlan", f"plan_{n}", f"n={n}, ε=0.01", ["sinkhornPlan"], ["NumPy a[:,None]*b[None,:]*exp((f[:,None]+g[None,:]-C)/ε)"],
         n=n, reg=0.01)
for n in SIZES["sinkhornDivergence"]:
    case("sinkhornDivergence", f"div_{n}", f"n={n}, d=2, ε=0.05",
         ["sinkhornDivergence", "3× pairwiseCost + sinkhornDivergence"],
         ["3× ot.sinkhorn2(method=sinkhorn_stabilized)", "ot.bregman.empirical_sinkhorn_divergence"],
         rows=[["sinkhornDivergence", "3× ot.sinkhorn2(method=sinkhorn_stabilized)"],
               ["3× pairwiseCost + sinkhornDivergence", "ot.bregman.empirical_sinkhorn_divergence"]], n=n, reg=0.05)
for n in SIZES["emd"]:
    case("emd", f"emd_{n}", f"n={n}, uniform", ["emd"], ["ot.emd2", "scipy.optimize.linear_sum_assignment"], n=n)
for n in SIZES["wasserstein1d"]:
    case("wasserstein1d", f"w1_{n}", f"n=m={n:,}, weighted", ["wasserstein1d(p=1)", "wasserstein1d(p=2)"],
         ["scipy.stats.wasserstein_distance", "ot.wasserstein_1d(p=1)", "ot.wasserstein_1d(p=2)"],
         rows=[["wasserstein1d(p=1)", "scipy.stats.wasserstein_distance"], ["wasserstein1d(p=1)", "ot.wasserstein_1d(p=1)"],
               ["wasserstein1d(p=2)", "ot.wasserstein_1d(p=2)"]], n=n)
for n in SIZES["slicedWasserstein"]:
    case("slicedWasserstein", f"sl_{n}", f"n={n:,}, d=3, {SLICED_L} directions", ["slicedWasserstein"],
         ["ot.sliced_wasserstein_distance"], n=n, L=SLICED_L)
for L in SIZES["randomDirections"]:
    case("randomDirections", f"rd_{L}", f"{L:,} directions, d=3", ["randomDirections"], ["ot.sliced.get_random_projections"],
         L=L, n=L)
for n in SIZES["sinkhornUnbalanced"]:
    case("sinkhornUnbalanced", f"unb_{n}", f"n={n}, ε=0.05, ρ=1", ["sinkhornUnbalanced"],
         ["ot.unbalanced.sinkhorn_unbalanced(method=sinkhorn_stabilized)", "ot.unbalanced.sinkhorn_unbalanced(method=sinkhorn)"],
         n=n, reg=0.05, reg_m=1.0)
for n in SIZES["barycenter"]:
    case("barycenter", f"bary_{n}", f"n={n}, k=4, ε=0.002", ["barycenter"],
         ["ot.bregman.barycenter(method=sinkhorn_log)", "ot.bregman.barycenter(method=sinkhorn)"], n=n, k=4, reg=0.002)
for n in SIZES["entropicGromovWasserstein"]:
    case("entropicGromovWasserstein", f"gw_{n}", f"n={n}, ε=0.05", ["entropicGromovWasserstein"], ["ot.gromov.entropic_gromov_wasserstein"],
         n=n, reg=0.05)
PDW = ["gudhi.wasserstein.wasserstein_distance(order=2)", "gudhi.hera.wasserstein_distance(order=2, delta=0.01)",
       "gudhi.hera.wasserstein_distance(order=2, delta=1e-6)", "persim.wasserstein"]
PDB = ["gudhi.bottleneck_distance(e=default)", "gudhi.bottleneck_distance(e=0)", "gudhi.hera.bottleneck_distance(delta=0)",
       "persim.bottleneck"]
for n in SIZES["diagramWasserstein"]:
    case("diagramWasserstein", f"pdw_{n}", f"{n} vs {n} pts, noisy copy", ["diagramWasserstein(order=2)", "diagramWasserstein(order=1)"],
         PDW, rows=[["diagramWasserstein(order=2)", p] for p in PDW[:3]] + [["diagramWasserstein(order=1)", PDW[3]]],
         a=f"pd_a_{n}", b=f"pd_b_{n}", n=n)
    case("diagramBottleneck", f"pdb_{n}", f"{n} vs {n} pts, noisy copy", ["diagramBottleneck"], PDB, a=f"pd_a_{n}", b=f"pd_b_{n}", n=n)
for n in SIZES["GpuSinkhorn.solve"]:
    gpu_py = ["ot.sinkhorn(method=sinkhorn_log) torch MPS f32", "ot.sinkhorn(method=sinkhorn_stabilized) torch MPS f32"]
    case("GpuSinkhorn.solve", f"gpu_{n}", f"n={n}, d=2, ε=0.01, f32", ["GpuSinkhorn.solve"], gpu_py,
         rows=[["GpuSinkhorn.solve", p] for p in gpu_py], n=n, reg=0.01, gpu=True)
MM_PY = ["numpy.matmul (f64)", "torch.matmul MPS f32 (device tensors)", "torch.matmul MPS f32 (host arrays in and out)"]
for n in SIZES["GpuMatmul.multiply"]:
    # multiply: host arrays in and out (wasm below the GPU crossover); product: matrices resident on the
    # GPU, the like-for-like counterpart of torch's device tensors
    case("GpuMatmul.multiply", f"mm_{n}", f"{n}×{n}·{n}×{n}", ["GpuMatmul.multiply", "GpuMatmul.product (device buffers)"],
         MM_PY, rows=[["GpuMatmul.multiply", p] for p in MM_PY] + [["GpuMatmul.product (device buffers)", MM_PY[1]]],
         n=n, gpu=True)


def grid(hi, lo):
    """1–3 steps from hi down to lo: 1e-3, 3e-4, 1e-4, ... (as in gen.py)"""
    out, k = [], int(round(-np.log10(hi)))
    while True:
        for v in (10.0 ** -k, 3 * 10.0 ** -(k + 1)):
            if v < lo * 0.99:
                return out
            out.append(float(f"{v:.0e}"))
        k += 1


# The protocol of gen.py, unchanged, plus the cap: a call whose first run
# takes longer than `cap_s` is recorded once and not repeated, and a
# calibration grid stops at its first value over the cap.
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
    "cap_s": 10.0,
    "sizes": SIZES,
}

(OUT / "manifest.json").write_text(json.dumps({"shapes": shapes, "cases": cases, "protocol": protocol}, indent=1, ensure_ascii=False))
print(f"wrote {len(shapes)} arrays and {len(cases)} cases to {OUT}")
