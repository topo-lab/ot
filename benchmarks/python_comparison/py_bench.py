#!/usr/bin/env python3
"""Python side of the comparison: the counterparts listed in data/manifest.json.

    python py_bench.py --round 1          # CPU counterparts, one timed round
    python py_bench.py --round 1 --gpu    # torch MPS counterparts (float32)
    python py_bench.py --calibrate        # stopping-parameter grids (CPU)
    python py_bench.py --calibrate --gpu  # stopping-parameter grids (MPS)
    --only <text>                         # cases whose id contains <text>
    --label <text>                        # counterparts whose label contains <text>

Protocol: one thread for every numeric library (set before NumPy loads), one
untimed call first (its result is the one checked), then timed calls of the
library function alone; the checks run after the timer, in float64. For MPS
the timer includes torch.mps.synchronize() so queued GPU work is counted.
Timings append to out/timings.jsonl.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import common as cm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--round", type=int, default=0)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--calibrate", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--label", default="")
args = ap.parse_args()

import gudhi  # noqa: E402
import gudhi.hera  # noqa: E402
import gudhi.wasserstein  # noqa: E402
import ot  # noqa: E402
import persim  # noqa: E402
import scipy  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.stats import wasserstein_distance  # noqa: E402

torch = None
if args.gpu:
    import torch

    torch.set_num_threads(1)
    assert torch.backends.mps.is_available(), "torch MPS backend not available"
    DEV = torch.device("mps")

MAN = cm.manifest()
CAL = MAN["protocol"]["calibration"]
PARAMS = cm.params()
SIDE = "py-mps" if args.gpu else "py"
cm.OUT.mkdir(exist_ok=True)


def is_mps(label):
    return "MPS" in label


def sync():
    if torch is not None:
        torch.mps.synchronize()


def bench(call, mps):
    """Untimed call (result returned for checks), then adaptive timed calls."""
    s = sync if mps else (lambda: None)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s()
        t0 = time.perf_counter()
        res = call()
        s()
        first = time.perf_counter() - t0
    notes = sorted({str(x.message)[:120] for x in w})
    runs = 1 if first > 5 else 2 if first > 1 else int(min(30, max(3, 1.0 / max(first, 1e-4))))
    ts = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(runs):
            s()
            t0 = time.perf_counter()
            call()
            s()
            ts.append((time.perf_counter() - t0) * 1e3)
    return res, ts, notes


def not_converged(notes):
    return any("converge" in m.lower() or "numitermax" in m.lower() or "max_iter" in m.lower() for m in notes)


def js_result(case_id, label):
    return cm.read_js(case_id, label)


def ref(case_id):
    """ot-wasm reference solution at the protocol's reference tolerance (js_bench.mjs --calibrate)."""
    cal = cm.read_cal("js", case_id)
    return cal.get("ref") if cal else None


def param(case, label):
    return PARAMS.get(case["id"], {}).get(label)


# --------------------------------------------------------------------------- cases
# Each builder returns (call, check): call() is the timed library call returning
# its native result; check(result) computes the untimed float64 checks.
def build(case, label, thr=None):
    fn, n = case["fn"], case.get("n")
    if fn == "pairwiseCost":
        x, y = cm.load(f"pc_x_{n}"), cm.load(f"pc_y_{n}")
        call = (lambda: cdist(x, y, "sqeuclidean")) if label.startswith("scipy") else (lambda: ot.dist(x, y, metric="sqeuclidean"))

        def check(M):
            ours = js_result(case["id"], "pairwiseCost(sqeuclidean)")
            out = {"max_abs": float(np.abs(M).max())}
            if ours is not None:
                out["max_abs_diff_vs_ours"] = float(np.abs(M - ours["cost"].reshape(M.shape)).max())
            return out
        return call, check

    if fn == "sinkhorn":
        a = b = cm.uniform(n)
        C, reg = cm.load(f"C_{n}"), case["reg"]
        method = label.split("method=")[1].rstrip(")")
        call = lambda: ot.sinkhorn(a, b, C, reg, method=method, numItermax=100000, stopThr=thr)
        return call, lambda G: cm.plan_stats(G, a, b, C)

    if fn == "sinkhornPlan":
        a = b = cm.uniform(n)
        C, reg = cm.load(f"C_{n}"), case["reg"]
        f, g = cm.load(f"plan_f_{n}"), cm.load(f"plan_g_{n}")
        call = lambda: a[:, None] * b[None, :] * np.exp((f[:, None] + g[None, :] - C) / reg)

        def check(P):
            ours = js_result(case["id"], "sinkhornPlan")
            out = cm.plan_stats(P, a, b, C)
            if ours is not None:
                out["max_abs_diff_vs_ours"] = float(np.abs(P - ours["plan"].reshape(P.shape)).max())
                out["max_abs"] = float(P.max())
            return out
        return call, check

    if fn == "sinkhornDivergence":
        a = b = cm.uniform(n)
        reg = case["reg"]
        x, y = cm.load(f"div_x_{n}"), cm.load(f"div_y_{n}")
        cxy, cxx, cyy = cm.load(f"div_cxy_{n}"), cm.load(f"div_cxx_{n}"), cm.load(f"div_cyy_{n}")
        if label.startswith("3×"):
            kw = dict(method="sinkhorn_stabilized", numItermax=100000, stopThr=thr)
            call = lambda: (ot.sinkhorn2(a, b, cxy, reg, **kw), ot.sinkhorn2(a, a, cxx, reg, **kw), ot.sinkhorn2(b, b, cyy, reg, **kw))
            value = lambda r: float(r[0] - 0.5 * (r[1] + r[2]))
        else:
            call = lambda: ot.bregman.empirical_sinkhorn_divergence(x, y, reg, a, b, numIterMax=100000, stopThr=thr)
            value = lambda r: float(r)

        def check(r):
            s = value(r)
            rf = ref(case["id"])
            return {"divergence": s, "div_rel": cm.rel(s, rf["divergence"]) if rf else None}
        return call, check

    if fn == "emd":
        a = b = cm.uniform(n)
        C = cm.load(f"C_{n}")
        if label == "ot.emd2":
            return (lambda: ot.emd2(a, b, C)), (lambda v: {"cost": float(v)})
        return (lambda: linear_sum_assignment(C)), (lambda rc: {"cost": float(C[rc[0], rc[1]].sum() / n)})

    if fn == "wasserstein1d":
        u, v, wa, wb = (cm.load(f"w1_{k}_{n}") for k in "uvab")
        if label.startswith("scipy"):
            call = lambda: wasserstein_distance(u, v, wa, wb)
        else:
            p = int(label[-2])
            call = lambda: ot.wasserstein_1d(u, v, wa, wb, p=p)
        return call, lambda r: {"value": float(r)}

    if fn == "slicedWasserstein":
        x, y, P = cm.load(f"sl_x_{n}"), cm.load(f"sl_y_{n}"), cm.load(f"sl_proj_{n}")
        a = b = cm.uniform(n)
        call = lambda: ot.sliced_wasserstein_distance(x, y, a, b, n_projections=case["L"], p=2, projections=P.T)
        return call, lambda r: {"value": float(r)}

    if fn == "randomDirections":
        L = case["L"]
        call = lambda: ot.sliced.get_random_projections(3, L, seed=1)
        return call, lambda P: {"shape": list(P.shape), "max_norm_err": float(np.abs(np.linalg.norm(P, axis=0) - 1).max())}

    if fn == "sinkhornUnbalanced":
        a = b = cm.uniform(n)
        C, reg, rm = cm.load(f"C_{n}"), case["reg"], case["reg_m"]
        method = label.split("method=")[1].rstrip(")")
        call = lambda: ot.unbalanced.sinkhorn_unbalanced(a, b, C, reg, rm, method=method, numItermax=100000, stopThr=thr)

        def check(G):
            out = cm.plan_stats(G, a, b, C)
            rf = ref(case["id"])
            if rf:
                out["plan_l1_ref"] = cm.l1(G, cm.plan_from_potentials(a, b, C, rf["f"], rf["g"], reg))
            return out
        return call, check

    if fn == "barycenter":
        A, C, reg = cm.load(f"bary_hists_{n}").T.copy(), cm.load(f"bary_cost_{n}"), case["reg"]
        w = cm.uniform(case["k"])
        method = label.split("method=")[1].rstrip(")")
        call = lambda: ot.bregman.barycenter(A, C, reg, weights=w, method=method, numItermax=100000, stopThr=thr)

        def check(p):
            rf = ref(case["id"])
            return {"mass": float(np.sum(p)), "bary_l1_ref": cm.l1(p, rf["p"]) if rf else None, "p": np.asarray(p).tolist()}
        return call, check

    if fn == "gromovWasserstein":
        C1, C2, reg = cm.load(f"gw_d1_{n}"), cm.load(f"gw_d2_{n}"), case["reg"]
        p = cm.uniform(n)
        call = lambda: ot.gromov.entropic_gromov_wasserstein(C1, C2, p, p, "square_loss", epsilon=reg, max_iter=100000, tol=thr)

        def check(T):
            rf = ref(case["id"])
            out = {"gw_loss": cm.gw_loss(T, C1, C2), "marg_l1": cm.marg_l1(T, p, p)}
            if rf:
                out["plan_l1_ref"] = cm.l1(T, np.asarray(rf["plan"]).reshape(T.shape))
            return out
        return call, check

    if fn in ("diagramWasserstein", "diagramBottleneck"):
        X, Y = cm.load(case["a"]), cm.load(case["b"])
        calls = {
            "gudhi.wasserstein.wasserstein_distance(order=2)": lambda: gudhi.wasserstein.wasserstein_distance(X, Y, order=2, internal_p=np.inf),
            "gudhi.hera.wasserstein_distance(order=2, delta=0.01)": lambda: gudhi.hera.wasserstein_distance(X, Y, order=2, internal_p=np.inf, delta=0.01),
            "gudhi.hera.wasserstein_distance(order=2, delta=1e-6)": lambda: gudhi.hera.wasserstein_distance(X, Y, order=2, internal_p=np.inf, delta=1e-6),
            "persim.wasserstein": lambda: persim.wasserstein(X, Y),
            "gudhi.bottleneck_distance(e=default)": lambda: gudhi.bottleneck_distance(X, Y),
            "gudhi.bottleneck_distance(e=0)": lambda: gudhi.bottleneck_distance(X, Y, 0),
            "gudhi.hera.bottleneck_distance(delta=0)": lambda: gudhi.hera.bottleneck_distance(X, Y, delta=0),
            "persim.bottleneck": lambda: persim.bottleneck(X, Y),
        }
        return calls[label], lambda r: {"value": float(r)}

    if fn == "GpuSinkhorn.solve":
        x, y, reg = cm.load(f"gpu_x_{n}"), cm.load(f"gpu_y_{n}"), case["reg"]
        xt = torch.tensor(x, dtype=torch.float32, device=DEV)
        yt = torch.tensor(y, dtype=torch.float32, device=DEV)
        if label.startswith("ot.dist"):
            return (lambda: ot.dist(xt, yt)), (lambda M: {"dtype": str(M.dtype)})
        M = ot.dist(xt, yt)  # float32 on the GPU, built outside the timer
        at = torch.full((n,), 1.0 / n, dtype=torch.float32, device=DEV)
        method = label.split("method=")[1].split(")")[0]
        call = lambda: ot.sinkhorn(at, at, M, reg, method=method, numItermax=20000, stopThr=thr)

        def check(G):
            a = cm.uniform(n)
            Gc = G.cpu().numpy()  # float32 plan, widened block by block below
            out = cm.plan_stats_blocked(lambda i0, i1: Gc[i0:i1].astype(np.float64), a, a, cm.sq_cost_rows(x, y))
            out["dtype"] = str(G.dtype)
            rf = ref(case["id"])
            if rf:
                out["cost_rel_ref"] = cm.rel(out["cost"], rf["transportCost"])
            return out
        return call, check

    if fn == "GpuMatmul.multiply":
        A, B = cm.load(f"mm_a_{n}"), cm.load(f"mm_b_{n}")
        exact = None

        def check(Cm):
            nonlocal exact
            if exact is None:
                exact = A @ B
            Cm = Cm.cpu().numpy() if hasattr(Cm, "cpu") else np.asarray(Cm)
            return {"rel_err": float(np.abs(Cm.astype(np.float64) - exact).max() / np.abs(exact).max()), "dtype": str(Cm.dtype)}
        if label.startswith("numpy"):
            return (lambda: A @ B), check
        A32, B32 = A.astype(np.float32), B.astype(np.float32)
        if "device tensors" in label:
            At, Bt = torch.from_numpy(A32).to(DEV), torch.from_numpy(B32).to(DEV)
            return (lambda: At @ Bt), check
        return (lambda: (torch.from_numpy(A32).to(DEV) @ torch.from_numpy(B32).to(DEV)).cpu().numpy()), check

    raise KeyError(fn)


def cold_import(runs=5):
    code = "import time; t = time.perf_counter(); import ot; print((time.perf_counter() - t) * 1e3)"
    env = dict(os.environ)
    ts = [float(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout.split()[-1])
          for _ in range(runs + 1)]
    return ts[1:]


# --------------------------------------------------------------------------- main
def selected():
    for case in MAN["cases"]:
        if args.only and args.only not in case["id"]:
            continue
        for label in case["py"]:
            if is_mps(label) == args.gpu and args.label in label:
                yield case, label


def env_info():
    info = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pot": ot.__version__,
            "gudhi": gudhi.__version__, "persim": getattr(persim, "__version__", "?"), "threads": os.environ["OMP_NUM_THREADS"]}
    if torch is not None:
        info["torch"] = torch.__version__
    return info


def calibrate():
    out = {"env": env_info(), "runs": []}
    for case in MAN["cases"]:
        spec = CAL.get(case["fn"])
        if spec is None or (args.only and args.only not in case["id"]):
            continue
        for label in case["py"]:
            if is_mps(label) != args.gpu or label.startswith("ot.dist") or args.label not in label:
                continue
            for thr in spec["py"]:
                call, check = build(case, label, thr)
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    sync()
                    t0 = time.perf_counter()
                    res = call()
                    sync()
                    ms = (time.perf_counter() - t0) * 1e3
                notes = sorted({str(x.message)[:120] for x in w})
                chk = check(res)
                out["runs"].append({"case": case["id"], "label": label, "param": thr, "ms": ms, "check": chk,
                                    "capped": not_converged(notes), "warnings": notes})
                print(f"cal {case['id']:<10} {label[:58]:<58} {thr:<8.0e} {ms:9.1f} ms  {spec['measure']}={chk.get(spec['measure'])}", flush=True)
    # merge: an --only/--label run replaces just the (case, label) pairs it ran
    path = cm.OUT / "cal" / f"{SIDE}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        done = {(r["case"], r["label"]) for r in out["runs"]}
        out["runs"] = [r for r in json.loads(path.read_text())["runs"] if (r["case"], r["label"]) not in done] + out["runs"]
    path.write_text(json.dumps(out, indent=1))


def timed_round():
    with open(cm.OUT / "timings.jsonl", "a") as fh:
        for case, label in selected():
            thr = param(case, label)
            if case["fn"] in CAL and not label.startswith("ot.dist") and thr is None:
                sys.exit(f"no calibrated parameter for {case['id']} / {label}: run calibrate.py first")
            if case["fn"] == "initOt":
                ts, chk, notes = cold_import(), {}, []
            else:
                call, check = build(case, label, thr)
                res, ts, notes = bench(call, is_mps(label))
                chk = check(res)
                chk["capped"] = not_converged(notes)
            rec = {"side": SIDE, "round": args.round, "case": case["id"], "label": label, "param": thr, "times_ms": ts,
                   "check": chk, "warnings": notes, "env": env_info(), "load": os.getloadavg()}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"{case['id']:<10} {label[:62]:<62} min {min(ts):10.2f}  med {float(np.median(ts)):10.2f} ms  "
                  f"{json.dumps(chk)[:110]}", flush=True)


if args.calibrate:
    calibrate()
else:
    timed_round()
