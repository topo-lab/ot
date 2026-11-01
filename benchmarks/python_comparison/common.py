"""Shared paths, loaders and error measures for the comparison harness.

Every accuracy number in RESULTS.md is computed by the functions below, in
NumPy float64, from what each library returned: POT plans in py_bench.py,
topolab OT potentials/plans in calibrate.py and report.py. Nothing here runs
inside a timer.
"""
import json
import os
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
# OTB_SET=sweep selects the size sweep (gen_sweep.py, run_sweep.sh): data_sweep/ and out_sweep/.
SET = os.environ.get("OTB_SET", "")
DATA = HERE / (f"data_{SET}" if SET else "data")
OUT = HERE / (f"out_{SET}" if SET else "out")


def manifest():
    return json.loads((DATA / "manifest.json").read_text())


_SHAPES = None


def load(name):
    global _SHAPES
    if _SHAPES is None:
        _SHAPES = manifest()["shapes"]
    return np.fromfile(DATA / f"{name}.bin", dtype="<f8").reshape(_SHAPES[name])


def uniform(n):
    return np.full(n, 1.0 / n)


# ------------------------------------------------------------------ out/
def decode(meta, d):
    """Replace {"bin": file, "dtype": ...} entries (large arrays the runners wrote) and numeric
    lists (small arrays, written inline) by arrays."""
    out = dict(meta)
    for k, v in meta.items():
        if isinstance(v, dict) and "bin" in v:
            out[k] = np.fromfile(d / v["bin"], dtype=v["dtype"])
        elif isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
            out[k] = np.asarray(v, dtype=np.float64)
    return out


def read_js(case_id, label, kind="js"):
    """Result a topolab OT runner saved in out/<kind>/<case>.json (kind: js or gpu)."""
    d = OUT / kind
    p = d / f"{case_id}.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text()).get(label)
    return None if meta is None else decode(meta, d)


def read_cal(kind, case_id):
    """Calibration output of a topolab OT runner (kind: js or gpu), arrays decoded."""
    d = OUT / "cal" / kind
    p = d / f"{case_id}.json"
    if not p.exists():
        return None
    cal = json.loads(p.read_text())
    for r in cal.get("runs", []):
        r["result"] = decode(r["result"], d)
    if "ref" in cal:
        cal["ref"] = decode(cal["ref"], d)
    return cal


# ------------------------------------------------------------------ plans
def plan_from_potentials(a, b, C, f, g, reg):
    """topolab OT's plan convention: P_ij = a_i b_j exp((f_i + g_j − C_ij)/ε)."""
    return a[:, None] * b[None, :] * np.exp((np.asarray(f, float)[:, None] + np.asarray(g, float)[None, :] - C) / reg)


def plan_stats(P, a, b, C):
    """L¹ marginal errors, transport cost ⟨P, C⟩ and mass of a dense plan (f64)."""
    P = np.asarray(P, dtype=np.float64)
    r, c = P.sum(1), P.sum(0)
    return {"row_l1": float(np.abs(r - a).sum()), "col_l1": float(np.abs(c - b).sum()),
            "marg_l1": float(np.abs(r - a).sum() + np.abs(c - b).sum()),
            "cost": float((P * C).sum()), "mass": float(P.sum())}


def plan_stats_blocked(rows, a, b, C_rows, block=512):
    """plan_stats for an n×m plan delivered in row blocks: rows(i0, i1) -> P[i0:i1] (f64)."""
    n = len(a)
    col = np.zeros(len(b))
    row_err = cost = mass = 0.0
    for i0 in range(0, n, block):
        i1 = min(n, i0 + block)
        P = np.asarray(rows(i0, i1), dtype=np.float64)
        r = P.sum(1)
        row_err += float(np.abs(r - a[i0:i1]).sum())
        col += P.sum(0)
        cost += float((P * C_rows(i0, i1)).sum())
        mass += float(r.sum())
    col_err = float(np.abs(col - b).sum())
    return {"row_l1": row_err, "col_l1": col_err, "marg_l1": row_err + col_err, "cost": cost, "mass": mass}


def sq_cost_rows(x, y):
    """Row blocks of the squared-Euclidean cost, (x_i − y_j)² summed per coordinate."""
    return lambda i0, i1: ((x[i0:i1, None, :] - y[None, :, :]) ** 2).sum(-1)


def potentials_stats_blocked(a, b, x, y, f, g, reg, block=512):
    """plan_stats of the plan defined by potentials on the cost between point sets x, y."""
    C_rows = sq_cost_rows(x, y)
    f, g = np.asarray(f, float), np.asarray(g, float)
    rows = lambda i0, i1: a[i0:i1, None] * b[None, :] * np.exp((f[i0:i1, None] + g[None, :] - C_rows(i0, i1)) / reg)
    return plan_stats_blocked(rows, a, b, C_rows, block)


def marg_l1(P, a, b):
    P = np.asarray(P, dtype=np.float64)
    return float(np.abs(P.sum(1) - a).sum() + np.abs(P.sum(0) - b).sum())


def gw_loss(T, C1, C2):
    """Square-loss Gromov–Wasserstein objective Σ (C1_ik − C2_jl)² T_ij T_kl (symmetric C1, C2)."""
    T = np.asarray(T, dtype=np.float64)
    r, c = T.sum(1), T.sum(0)
    return float(r @ (C1 ** 2) @ r + c @ (C2 ** 2) @ c - 2.0 * np.sum(T * (C1 @ T @ C2.T)))


def l1(u, v):
    return float(np.abs(np.asarray(u, float) - np.asarray(v, float)).sum())


def rel(u, v):
    return abs(u - v) / max(abs(v), 1e-300)


# ------------------------------------------------------------------ protocol
def choose(grid, errors, target):
    """Loosest grid value (grid ordered loose → tight) whose error is ≤ target; (value, met)."""
    for v, e in zip(grid, errors):
        if e is not None and e <= target:
            return v, True
    return grid[-1], False


def params():
    p = OUT / "params.json"
    return json.loads(p.read_text()) if p.exists() else {}
