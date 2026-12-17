#!/usr/bin/env python3
"""Generate ground-truth fixtures from POT (Python Optimal Transport, MIT).

POT is the test ORACLE only; no POT code is used in the Rust solvers (their
provenance is in docs/REFERENCES.md and THIRD_PARTY_LICENSES.md). Run:

    python3 scripts/gen_fixtures.py

Requires: numpy, POT >= 0.9. Writes test/fixtures/*.json.
"""
import json
import os
import sys
import argparse

import numpy as np
import ot

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out-dir", default=os.path.join(HERE, "..", "test", "fixtures"),
                    help="Generate into a scratch directory to check live oracles without overwriting committed fixtures")
OUT = parser.parse_args().out_dir
os.makedirs(OUT, exist_ok=True)


def dump(name, obj):
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print("wrote", path)


def rnd(seed):
    return np.random.default_rng(seed)


def simplex(rng, n):
    a = rng.random(n) + 0.1
    return a / a.sum()


def sq_cost(X, Y):
    return ot.dist(X, Y, metric="sqeuclidean")


# ---------------------------------------------------------------- sinkhorn
cases = []
for seed, (n, m, d, reg) in enumerate([
    (5, 5, 2, 1.0), (8, 6, 3, 0.5), (20, 25, 2, 0.1), (50, 40, 3, 0.05), (64, 64, 2, 0.02)
]):
    rng = rnd(100 + seed)
    X = rng.random((n, d))
    Y = rng.random((m, d))
    a = simplex(rng, n)
    b = simplex(rng, m)
    M = sq_cost(X, Y)
    G = ot.sinkhorn(a, b, M, reg, method="sinkhorn_log", numItermax=100000, stopThr=1e-12)
    cases.append({
        "n": n, "m": m, "d": d, "reg": reg,
        "x": X.ravel().tolist(), "y": Y.ravel().tolist(),
        "a": a.tolist(), "b": b.tolist(),
        "cost": M.ravel().tolist(),
        "plan": G.ravel().tolist(),
        "transport_cost": float((G * M).sum()),
        # entropic objective <G,M> + reg * sum G (log G - 1)
        "entropic_objective": float((G * M).sum() + reg * (G * (np.log(G + 1e-300) - 1)).sum()),
    })
dump("sinkhorn", {"oracle": "POT " + ot.__version__ + " ot.sinkhorn(method='sinkhorn_log')", "cases": cases})

# --------------------------------------------------------- sinkhorn divergence
cases = []
for seed, (n, m, d, reg) in enumerate([(10, 12, 2, 0.5), (30, 30, 3, 0.1), (40, 35, 2, 0.05)]):
    rng = rnd(200 + seed)
    X = rng.random((n, d))
    Y = rng.random((m, d))
    a = simplex(rng, n)
    b = simplex(rng, m)
    Mxy, Mxx, Myy = sq_cost(X, Y), sq_cost(X, X), sq_cost(Y, Y)
    kw = dict(method="sinkhorn_log", numItermax=100000, stopThr=1e-12)
    # POT's sinkhorn2 returns <G,M> (transport cost, no entropy term)
    xy = float(ot.sinkhorn2(a, b, Mxy, reg, **kw))
    xx = float(ot.sinkhorn2(a, a, Mxx, reg, **kw))
    yy = float(ot.sinkhorn2(b, b, Myy, reg, **kw))
    cases.append({
        "n": n, "m": m, "d": d, "reg": reg,
        "x": X.ravel().tolist(), "y": Y.ravel().tolist(),
        "a": a.tolist(), "b": b.tolist(),
        "ot_xy": xy, "ot_xx": xx, "ot_yy": yy,
        "divergence_transport_cost": xy - 0.5 * (xx + yy),
    })
dump("sinkhorn_divergence", {"oracle": "POT ot.sinkhorn2 (transport-cost form, no entropy)", "cases": cases})

# ---------------------------------------------------------------- exact EMD
cases = []
for seed, (n, m, d) in enumerate([(3, 3, 1), (4, 5, 2), (10, 10, 2), (25, 30, 3), (60, 50, 2), (128, 128, 2)]):
    rng = rnd(300 + seed)
    X = rng.random((n, d))
    Y = rng.random((m, d))
    a = simplex(rng, n)
    b = simplex(rng, m)
    M = sq_cost(X, Y)
    G, log = ot.emd(a, b, M, numItermax=1000000, log=True)
    cases.append({
        "n": n, "m": m, "d": d,
        "x": X.ravel().tolist(), "y": Y.ravel().tolist(),
        "a": a.tolist(), "b": b.tolist(),
        "cost": M.ravel().tolist(),
        "plan": G.ravel().tolist(),
        "emd": float(log["cost"]),
        "u": np.asarray(log["u"]).tolist(),
        "v": np.asarray(log["v"]).tolist(),
    })
# integer-cost assignment case (unique optimum up to ties not guaranteed; compare cost)
rng = rnd(399)
n = 12
M = rng.integers(0, 50, size=(n, n)).astype(float)
a = np.full(n, 1.0 / n)
G, log = ot.emd(a, a, M, log=True)
cases.append({"n": n, "m": n, "d": 0, "x": [], "y": [], "a": a.tolist(), "b": a.tolist(),
              "cost": M.ravel().tolist(), "plan": G.ravel().tolist(), "emd": float(log["cost"]),
              "u": np.asarray(log["u"]).tolist(), "v": np.asarray(log["v"]).tolist()})
dump("emd", {"oracle": "POT ot.emd (network simplex)", "cases": cases})

# ---------------------------------------------------------------- 1-D
cases = []
for seed, (n, m, p) in enumerate([(5, 7, 1), (5, 7, 2), (50, 40, 2), (100, 100, 1), (33, 65, 3)]):
    rng = rnd(400 + seed)
    x = rng.random(n) * 3 - 1
    y = rng.random(m) * 3 - 1
    a = simplex(rng, n)
    b = simplex(rng, m)
    w = float(ot.wasserstein_1d(x, y, a, b, p=p))  # returns W_p^p ... check docs: returns cost (W_p^p)
    cases.append({"n": n, "m": m, "p": p, "x": x.tolist(), "y": y.tolist(), "a": a.tolist(), "b": b.tolist(),
                  "wp_p": w})
dump("one_d", {"oracle": "POT ot.wasserstein_1d (returns W_p^p, i.e. the transport cost with |x-y|^p)", "cases": cases})

# ---------------------------------------------------------------- sliced
cases = []
for seed, (n, m, d, L, p) in enumerate([(20, 25, 2, 8, 2), (40, 40, 3, 16, 2), (30, 20, 4, 10, 1)]):
    rng = rnd(500 + seed)
    X = rng.random((n, d))
    Y = rng.random((m, d))
    a = simplex(rng, n)
    b = simplex(rng, m)
    P = rng.standard_normal((d, L))
    P /= np.linalg.norm(P, axis=0, keepdims=True)
    sw = float(ot.sliced_wasserstein_distance(X, Y, a, b, projections=P, p=p))
    cases.append({"n": n, "m": m, "d": d, "L": L, "p": p,
                  "x": X.ravel().tolist(), "y": Y.ravel().tolist(), "a": a.tolist(), "b": b.tolist(),
                  "projections": P.T.ravel().tolist(),  # L x d, row-major (one direction per row)
                  "sliced_wp": sw})  # POT returns (mean_l W_p^p)^(1/p)
dump("sliced", {"oracle": "POT ot.sliced_wasserstein_distance with explicit projections; returns (mean over slices of W_p^p)^(1/p)", "cases": cases})

# ---------------------------------------------------------------- unbalanced
cases = []
for seed, (n, m, d, reg, reg_m) in enumerate([(6, 5, 2, 0.5, 1.0), (20, 24, 2, 0.1, 0.5), (32, 32, 3, 0.05, 2.0)]):
    rng = rnd(600 + seed)
    X = rng.random((n, d))
    Y = rng.random((m, d))
    a = rng.random(n) + 0.1  # NOT normalised: different masses
    b = (rng.random(m) + 0.1) * 1.7
    M = sq_cost(X, Y)
    G = ot.unbalanced.sinkhorn_unbalanced(a, b, M, reg, reg_m, method="sinkhorn_stabilized", numItermax=100000, stopThr=1e-12)
    cases.append({"n": n, "m": m, "d": d, "reg": reg, "reg_m": reg_m,
                  "x": X.ravel().tolist(), "y": Y.ravel().tolist(), "a": a.tolist(), "b": b.tolist(),
                  "cost": M.ravel().tolist(), "plan": np.asarray(G).ravel().tolist(),
                  "transport_cost": float((np.asarray(G) * M).sum())})
dump("unbalanced", {"oracle": "POT ot.unbalanced.sinkhorn_unbalanced (KL marginal penalties, reg_m both sides)", "cases": cases})

# ---------------------------------------------------------------- barycenter (fixed support)
cases = []
for seed, (n, k, reg) in enumerate([(10, 2, 0.5), (30, 3, 0.1), (64, 4, 0.05)]):
    rng = rnd(700 + seed)
    xs = np.linspace(0, 1, n).reshape(-1, 1)
    M = sq_cost(xs, xs)
    A = np.stack([simplex(rng, n) for _ in range(k)], axis=1)  # n x k
    w = simplex(rng, k)
    bary = ot.bregman.barycenter(A, M, reg, weights=w, method="sinkhorn_log", numItermax=100000, stopThr=1e-12)
    cases.append({"n": n, "k": k, "reg": reg, "support": xs.ravel().tolist(), "cost": M.ravel().tolist(),
                  "hists": A.T.ravel().tolist(),  # k x n row-major
                  "weights": w.tolist(), "barycenter": np.asarray(bary).tolist()})
dump("barycenter", {"oracle": "POT ot.bregman.barycenter (iterative Bregman projections, fixed support)", "cases": cases})

# ---------------------------------------------------------------- gromov-wasserstein (reference only, entropic)
cases = []
for seed, (n, m, reg) in enumerate([(8, 8, 0.1), (20, 20, 0.05)]):
    rng = rnd(800 + seed)
    X = rng.random((n, 2)); Y = rng.random((m, 3))
    C1 = ot.dist(X, X); C2 = ot.dist(Y, Y)
    C1 /= C1.max(); C2 /= C2.max()
    p = np.full(n, 1 / n); q = np.full(m, 1 / m)
    G = ot.gromov.entropic_gromov_wasserstein(C1, C2, p, q, "square_loss", epsilon=reg, max_iter=10000, tol=1e-10)
    terms = ot.gromov.init_matrix(C1, C2, p, q, "square_loss")
    cases.append({"n": n, "m": m, "reg": reg, "c1": C1.ravel().tolist(), "c2": C2.ravel().tolist(),
                  "p": p.tolist(), "q": q.tolist(), "plan": np.asarray(G).ravel().tolist(),
                  "gw_discrepancy": float(ot.gromov.gwloss(*terms, G))})
dump("gromov", {"oracle": "POT ot.gromov.entropic_gromov_wasserstein square_loss", "cases": cases})
print("done")

# ======================================================================
# Second, independent oracle: SciPy (BSD-3). Not POT.
# ======================================================================
from scipy.optimize import linear_sum_assignment, linprog
from scipy.spatial.distance import cdist

# Independent cost checks for every metric, including fractional exponents:
# `minkowski` is the p-norm distance |x-y|_p in both SciPy's cdist and ot-core.
cases = []
for seed in range(24):
    rng = rnd(1200 + seed)
    d = 1 + seed % 4
    X = rng.normal(size=(3 + seed % 3, d))
    Y = rng.normal(size=(2 + seed % 4, d))
    metric = ["sqeuclidean", "euclidean", "minkowski"][seed % 3]
    p = [1.0, 1.5, 3.0][(seed // 3) % 3]
    M = cdist(X, Y, metric=metric, **({"p": p} if metric == "minkowski" else {}))
    cases.append({"x": X.ravel().tolist(), "y": Y.ravel().tolist(), "d": d, "metric": metric, "p": p, "cost": M.ravel().tolist()})
dump("pairwise_cost", {"oracle": "SciPy " + __import__("scipy").__version__ + " cdist", "cases": cases})

# --- assignment (uniform weights, square): Jonker-Volgenant via SciPy
cases = []
for seed, n in enumerate([3, 8, 16, 40]):
    rng = rnd(900 + seed)
    M = rng.random((n, n)) * 10
    r, c = linear_sum_assignment(M)
    cases.append({"n": n, "cost": M.ravel().tolist(), "opt": float(M[r, c].sum()),
                  "assignment": c.tolist()})
dump("assignment_scipy", {"oracle": "scipy.optimize.linear_sum_assignment (LAPJV)", "cases": cases})

# --- transportation LP solved by SciPy HiGHS (tiny sizes), incl. zero weights
cases = []
for seed, (n, m) in enumerate([(2, 3), (4, 4), (5, 7), (9, 6)]):
    rng = rnd(950 + seed)
    a = simplex(rng, n)
    b = simplex(rng, m)
    if seed >= 2:  # exercise zero-mass atoms
        a[0] = 0.0; a /= a.sum()
        b[-1] = 0.0; b /= b.sum()
    M = rng.random((n, m)) * 5
    # variables P_ij row-major; equality constraints rows then cols
    A_eq = np.zeros((n + m, n * m))
    for i in range(n):
        A_eq[i, i * m:(i + 1) * m] = 1
    for j in range(m):
        A_eq[n + j, j::m] = 1
    res = linprog(M.ravel(), A_eq=A_eq, b_eq=np.concatenate([a, b]), bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    cases.append({"n": n, "m": m, "a": a.tolist(), "b": b.tolist(), "cost": M.ravel().tolist(), "opt": float(res.fun)})
dump("emd_scipy_lp", {"oracle": "scipy.optimize.linprog(method='highs') on the transportation LP", "cases": cases})

# --- 1-D Gaussian closed form: W2^2 = (m1-m2)^2 + (s1-s2)^2 (Villani 2003), via quantile discretisation
from math import erf, sqrt
cases = []
for seed, (m1, s1, m2, s2) in enumerate([(0.0, 1.0, 2.0, 1.0), (0.0, 1.0, 0.0, 3.0), (-1.0, 0.5, 2.5, 1.5)]):
    n = 4000
    # midpoint quantiles of each Gaussian give an n-atom uniform-weight discretisation
    from scipy.stats import norm
    q = (np.arange(n) + 0.5) / n
    x = norm.ppf(q, loc=m1, scale=s1)
    y = norm.ppf(q, loc=m2, scale=s2)
    cases.append({"n": n, "x": x.tolist(), "y": y.tolist(), "w2_sq_exact": (m1 - m2) ** 2 + (s1 - s2) ** 2})
dump("gaussian_1d", {"oracle": "closed form W2^2 between 1-D Gaussians (quantile discretisation, n=4000)", "cases": cases})

# --- POT: extra Sinkhorn cases with zero weights and both POT methods, plus Sinkhorn–Knopp fixtures at large eps
cases = []
for seed, (n, m, d, reg) in enumerate([(12, 9, 2, 0.3), (30, 30, 2, 2.0)]):
    rng = rnd(1000 + seed)
    X = rng.random((n, d)); Y = rng.random((m, d))
    a = simplex(rng, n); b = simplex(rng, m)
    a[1] = 0.0; a /= a.sum()
    b[0] = 0.0; b /= b.sum()
    M = sq_cost(X, Y)
    G = ot.sinkhorn(a, b, M, reg, method="sinkhorn_log", numItermax=100000, stopThr=1e-12)
    G2 = ot.sinkhorn(a, b, M, reg, method="sinkhorn", numItermax=100000, stopThr=1e-12)
    cases.append({"n": n, "m": m, "reg": reg, "a": a.tolist(), "b": b.tolist(), "cost": M.ravel().tolist(),
                  "plan": G.ravel().tolist(), "plan_dense_method": np.asarray(G2).ravel().tolist(),
                  "transport_cost": float((G * M).sum())})
dump("sinkhorn_zero_weights", {"oracle": "POT ot.sinkhorn with zero-mass atoms, methods sinkhorn_log and sinkhorn", "cases": cases})

# --- POT: unbalanced with different reg_m per side is not exposed in ot-core; add 1-D wasserstein with unnormalised weights & p=1.5
cases = []
for seed in range(3):
    rng = rnd(1100 + seed)
    n, m = 15 + seed, 20 - seed
    x = rng.random(n); y = rng.random(m)
    a = rng.random(n) * 3; b = rng.random(m) * 0.2
    p = 1.5
    w = float(ot.wasserstein_1d(x, y, a / a.sum(), b / b.sum(), p=p))
    cases.append({"p": p, "x": x.tolist(), "y": y.tolist(), "a": a.tolist(), "b": b.tolist(), "wp_p": w})
dump("one_d_unnormalised", {"oracle": "POT ot.wasserstein_1d with normalised copies of unnormalised weights, p=1.5", "cases": cases})

# NOTE: POT's `barycenter_debiased` was tried as an oracle and dropped: with
# stopThr=0 its output still drifts by ~1e-2 after 60k iterations on these
# inputs (see crates/ot-core/src/barycenter.rs). No fixture is written.
print("done (scipy + extra)")

# ======================================================================
# Persistence-diagram distances. Oracles: GUDHI (MIT) — wasserstein_distance
# (POT's exact network simplex on the diagonal-augmented problem) and
# bottleneck_distance(e=0) — and Hera (BSD-3, via GUDHI) bottleneck with
# delta=0, all used as black boxes; plus brute force over every partial
# matching on tiny diagrams (written here, independent of both).
# Infinite coordinates and distances are written as the strings "inf"/"-inf".
# ======================================================================
import itertools
import gudhi
import gudhi.hera
import gudhi.wasserstein


def enc(v):
    v = float(v)
    if v == np.inf:
        return "inf"
    if v == -np.inf:
        return "-inf"
    return v


def flat(D):
    return [enc(c) for pt in D for c in pt]


def lp(u, v, p):
    d = np.abs(np.asarray(u) - np.asarray(v))
    return float(d.max()) if p == np.inf else float((d ** p).sum() ** (1.0 / p))


def to_diag(u, p):
    # L_p distance from (b, d) to the diagonal: (d - b) 2^{1/p - 1}
    return (u[1] - u[0]) * (0.5 if p == np.inf else 2.0 ** (1.0 / p - 1.0))


def brute(X, Y, q, p):
    """(W_q^q, bottleneck) by enumerating every partial matching (finite diagrams)."""
    n, m = len(X), len(Y)
    best_w, best_b = np.inf, np.inf
    for k in range(min(n, m) + 1):
        for xs in itertools.combinations(range(n), k):
            for ys in itertools.permutations(range(m), k):
                pairs = list(zip(xs, ys))
                w, b = 0.0, 0.0
                for i, j in pairs:
                    c = lp(X[i], Y[j], p)
                    w += c ** q
                    b = max(b, lp(X[i], Y[j], np.inf))
                for i in set(range(n)) - set(xs):
                    w += to_diag(X[i], p) ** q
                    b = max(b, to_diag(X[i], np.inf))
                for j in set(range(m)) - set(ys):
                    w += to_diag(Y[j], p) ** q
                    b = max(b, to_diag(Y[j], np.inf))
                best_w, best_b = min(best_w, w), min(best_b, b)
    return best_w, best_b


def diagram(rng, n, kind):
    if kind == "noisy":  # filled in below from the X diagram
        return None
    if kind == "exp":  # births uniform, persistence exponential (the benchmark's shape)
        b = rng.random(n)
        return np.stack([b, b + rng.exponential(1 / 8, n)], axis=1)
    if kind == "grid":  # integer grid: ties, duplicates, points on the diagonal
        b = rng.integers(0, 6, n).astype(float)
        return np.stack([b, b + rng.integers(0, 5, n)], axis=1)
    b = rng.random(n) * 2  # wide uniform
    return np.stack([b, b + rng.random(n) * 1.5], axis=1)


def essential(rng, counts):
    pts = []
    for _ in range(counts[0]):
        pts.append([float(rng.integers(0, 8)) * 0.5, np.inf])
    for _ in range(counts[1]):
        pts.append([-np.inf, float(rng.random())])
    for _ in range(counts[2]):
        pts.append([-np.inf, np.inf])
    return pts


cases = []
PS = [1.0, 2.0, np.inf]
spec = [  # (n, m, kind, essential counts X, essential counts Y)
    (0, 0, "exp", (0, 0, 0), (0, 0, 0)),
    (0, 3, "exp", (0, 0, 0), (0, 0, 0)),
    (1, 1, "wide", (0, 0, 0), (0, 0, 0)),
    (2, 3, "wide", (0, 0, 0), (0, 0, 0)),
    (3, 3, "grid", (0, 0, 0), (0, 0, 0)),
    (4, 4, "exp", (0, 0, 0), (0, 0, 0)),
    (4, 2, "grid", (0, 0, 0), (0, 0, 0)),
    (20, 17, "exp", (0, 0, 0), (0, 0, 0)),
    (30, 30, "grid", (0, 0, 0), (0, 0, 0)),
    (12, 15, "wide", (3, 2, 1), (3, 2, 1)),
    (5, 5, "grid", (2, 0, 0), (2, 0, 0)),
    (6, 4, "exp", (1, 0, 0), (2, 0, 0)),   # essential counts differ: +inf
    (100, 120, "exp", (0, 0, 0), (0, 0, 0)),
    (250, 250, "exp", (0, 0, 0), (0, 0, 0)),
    (200, 180, "grid", (0, 0, 0), (0, 0, 0)),
    (60, 60, "noisy", (0, 0, 0), (0, 0, 0)),     # Y = X + noise: bottleneck is a point-point distance
    (300, 300, "noisy", (0, 0, 0), (0, 0, 0)),
]
for seed, (n, m, kind, ex, ey) in enumerate(spec):
    rng = rnd(1200 + seed)
    if kind == "noisy":
        Xf = diagram(rng, n, "exp")
        Yf = Xf + rng.uniform(-0.004, 0.004, Xf.shape)
        Yf[:, 1] = np.maximum(Yf[:, 1], Yf[:, 0])
    else:
        Xf, Yf = diagram(rng, n, kind), diagram(rng, m, kind)
    X = [list(r) for r in Xf] + essential(rng, ex)
    Y = [list(r) for r in Yf] + essential(rng, ey)
    rng.shuffle(X)
    rng.shuffle(Y)
    Xa, Ya = np.array(X, dtype=float).reshape(-1, 2), np.array(Y, dtype=float).reshape(-1, 2)
    w = {}
    for q in (1.0, 2.0, 3.0):
        for p in PS:
            w[f"{q:g},{'inf' if p == np.inf else f'{p:g}'}"] = enc(
                gudhi.wasserstein.wasserstein_distance(Xa, Ya, order=q, internal_p=p))
    bn = enc(gudhi.bottleneck_distance(Xa, Ya, e=0))
    bh = enc(gudhi.hera.bottleneck_distance(Xa, Ya, delta=0))
    case = {"kind": kind, "x": flat(X), "y": flat(Y), "wasserstein": w,
            "bottleneck_gudhi": bn, "bottleneck_hera": bh}
    if n <= 4 and m <= 4 and ex == (0, 0, 0) and ey == (0, 0, 0):
        case["brute"] = {k: None for k in w}
        bb = None
        for q in (1.0, 2.0, 3.0):
            for p in PS:
                ww, bb = brute(Xf, Yf, q, p)
                case["brute"][f"{q:g},{'inf' if p == np.inf else f'{p:g}'}"] = ww ** (1.0 / q)
        case["brute_bottleneck"] = bb
    cases.append(case)
dump("persistence", {"oracle": "GUDHI " + gudhi.__version__ + " wasserstein_distance (POT " + ot.__version__ + " exact) and bottleneck_distance(e=0); Hera bottleneck (delta=0); brute force over partial matchings for n, m <= 4. Keys of 'wasserstein' are 'order,internal_p'.", "cases": cases})
print("done (persistence)")
