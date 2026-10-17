"""Record numeric arguments of installed POT calls made by its pinned tests.

This is an independently written observation harness, not an upstream test
translation. Upstream sources remain ignored. Only numeric data, identifiers
and original control values leave the source checkout.
"""
import functools
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

for backend in ("PYTORCH", "JAX", "CUPY", "TENSORFLOW"):
    os.environ[f"POT_BACKEND_DISABLE_{backend}"] = "1"

import numpy as np
import ot
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = HERE / "sources/pot"
DEST = ROOT / "packages/ot-wasm/test/fixtures/upstream/pot"
CASES = {}
SKIPPED = {}
ACTIVE = None


def numeric(value):
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("nonfinite data")
    return array


def save_case(kind, parameters, name, controls):
    key = hashlib.sha256(json.dumps([kind, parameters], sort_keys=True).encode()).hexdigest()[:16]
    if key not in CASES:
        CASES[key] = dict(id=f"{kind}-{key}", kind=kind, input=parameters, sources=[], original_controls=[])
    case = CASES[key]
    source = dict(path=ACTIVE.split("::")[0], test=ACTIVE.split("::", 1)[1], call=name)
    if source not in case["sources"]:
        case["sources"].append(source)
    controls = {k: str(v) if not isinstance(v, (str, bool, int, float, type(None))) else v
                for k, v in controls.items()}
    if controls not in case["original_controls"]:
        case["original_controls"].append(controls)


def extract(kind, bound):
    p = bound.arguments
    if kind in ("emd", "sinkhorn", "unbalanced"):
        M = numeric(p["M"])
        if M.ndim != 2 or M.size > 10000:
            raise ValueError("matrix shape or corpus size limit")
        a, b = numeric(p["a"]), numeric(p["b"])
        if a.size == 0:
            a = np.ones(M.shape[0]) / M.shape[0]
        if b.size == 0:
            b = np.ones(M.shape[1]) / M.shape[1]
        if a.ndim != 1 or b.ndim != 1 or M.shape != (len(a), len(b)):
            raise ValueError("batched or malformed marginals")
        if min(a.min(), b.min()) < 0 or a.sum() <= 0 or b.sum() <= 0:
            raise ValueError("invalid weights")
        data = dict(a=a.tolist(), b=b.tolist(), M=M.ravel().tolist())
        if kind != "emd":
            data["reg"] = float(p["reg"])
            if data["reg"] <= 0:
                raise ValueError("invalid regularization")
        if kind == "unbalanced":
            if p.get("reg_type", "kl") != "entropy" or p.get("c") is not None:
                raise ValueError("KL-reference entropy or custom reference measure is outside ot-wasm's entropy convention")
            penalty = numeric(p["reg_m"])
            if penalty.size != 1 or penalty.item() <= 0:
                raise ValueError("asymmetric marginal penalties or invalid penalty")
            data["regM"] = penalty.item()
        elif not np.isclose(a.sum(), b.sum(), rtol=1e-9, atol=0):
            raise ValueError("unequal balanced masses")
        return data
    if kind == "one_d":
        x, y = numeric(p["u_values"]), numeric(p["v_values"])
        if x.ndim != 1 or y.ndim != 1 or x.size + y.size > 2000:
            raise ValueError("batched quantiles or corpus size limit")
        a, b = p.get("u_weights"), p.get("v_weights")
        a = np.ones(len(x)) / len(x) if a is None else numeric(a)
        b = np.ones(len(y)) / len(y) if b is None else numeric(b)
        return dict(x=x.tolist(), y=y.tolist(), a=a.tolist(), b=b.tolist(), p=float(p.get("p", 1)))
    if kind == "sliced":
        x, y = numeric(p["X_s"]), numeric(p["X_t"])
        projections = p.get("projections")
        if projections is None:
            raise ValueError("projections must be captured from the logged result")
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
            raise ValueError("invalid cloud shapes")
        a, b = p.get("a"), p.get("b")
        a = np.ones(len(x)) / len(x) if a is None else numeric(a)
        b = np.ones(len(y)) / len(y) if b is None else numeric(b)
        return dict(x=x.ravel().tolist(), y=y.ravel().tolist(), d=x.shape[1],
                    a=a.tolist(), b=b.tolist(), projections=numeric(projections).T.ravel().tolist(),
                    p=float(p.get("p", 2)))
    if kind == "barycenter":
        A, M = numeric(p["A"]), numeric(p["M"])
        if M.size > 10000 or A.ndim != 2 or M.shape != (A.shape[0], A.shape[0]):
            raise ValueError("matrix shape or corpus size limit")
        weights = p.get("weights")
        weights = np.ones(A.shape[1]) / A.shape[1] if weights is None else numeric(weights)
        if float(p["reg"]) <= 0:
            raise ValueError("invalid regularization")
        return dict(hists=A.T.ravel().tolist(), n=A.shape[0], M=M.ravel().tolist(),
                    weights=weights.tolist(), reg=float(p["reg"]))
    if kind == "gromov":
        if p.get("loss_fun", "square_loss") != "square_loss" or p.get("solver", "PGD") != "PGD":
            raise ValueError("only entropic square-loss PGD has a corresponding API")
        C1, C2 = numeric(p["C1"]), numeric(p["C2"])
        if max(C1.size, C2.size) > 400 or not np.allclose(C1, C1.T) or not np.allclose(C2, C2.T):
            raise ValueError("asymmetric structures or corpus size limit")
        a, b = p.get("p"), p.get("q")
        a = np.ones(len(C1)) / len(C1) if a is None else numeric(a)
        b = np.ones(len(C2)) / len(C2) if b is None else numeric(b)
        G0 = p.get("G0")
        return dict(C1=C1.ravel().tolist(), C2=C2.ravel().tolist(), a=a.tolist(), b=b.tolist(),
                    reg=float(p.get("epsilon", .1)),
                    initialPlan=(np.outer(a, b) if G0 is None else numeric(G0)).ravel().tolist())
    raise ValueError(kind)


def observe(module, name, kind):
    original = getattr(module, name)
    signature = inspect.signature(original)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        before = signature.bind(*args, **kwargs)
        before.apply_defaults()
        seed = copy.deepcopy(before.arguments.get("seed")) if kind == "sliced" else None
        result = original(*args, **kwargs)
        if ACTIVE:
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                if kind == "sliced" and bound.arguments.get("projections") is None:
                    if isinstance(result, tuple) and "projections" in result[1]:
                        bound.arguments["projections"] = result[1]["projections"]
                    else:
                        if seed is None:
                            raise ValueError("unseeded projections are not reproducible")
                        bound.arguments["projections"] = ot.sliced.get_random_projections(
                            np.asarray(bound.arguments["X_s"]).shape[1],
                            bound.arguments["n_projections"], seed=seed)
                save_case(kind, extract(kind, bound), name,
                          {k: v for k, v in bound.arguments.items()
                           if k in ("method", "stopThr", "numItermax", "max_iter", "tol", "solver", "reg_type")})
            except (ValueError, TypeError, KeyError, IndexError) as error:
                SKIPPED[(ACTIVE, name, str(error))] = True
        return result
    setattr(module, name, wrapper)


class Capture:
    def pytest_runtest_setup(self, item):
        global ACTIVE
        ACTIVE = item.nodeid

    def pytest_runtest_teardown(self, item):
        global ACTIVE
        ACTIVE = None


def main():
    for module, name, kind in [
        (ot, "emd", "emd"), (ot, "emd2", "emd"),
        (ot, "sinkhorn", "sinkhorn"), (ot, "sinkhorn2", "sinkhorn"),
        (ot, "wasserstein_1d", "one_d"), (ot.lp, "wasserstein_1d", "one_d"),
        (ot, "sliced_wasserstein_distance", "sliced"),
        (ot, "barycenter", "barycenter"), (ot.bregman, "barycenter", "barycenter"),
        (ot.unbalanced, "sinkhorn_unbalanced", "unbalanced"),
        (ot.gromov, "entropic_gromov_wasserstein", "gromov"),
        (ot.gromov, "entropic_gromov_wasserstein2", "gromov"),
    ]:
        observe(module, name, kind)
    # Import installed POT before changing directory: source checkout has no built extension.
    os.chdir(SOURCE)
    status = pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider", *sys.argv[1:]], plugins=[Capture()])
    DEST.mkdir(parents=True, exist_ok=True)
    (HERE / "captured_pot.json").write_text(json.dumps(list(CASES.values()), allow_nan=False))
    (HERE / "capture_skips.json").write_text(json.dumps([dict(test=t, call=n, reason=r) for t, n, r in SKIPPED], indent=2))
    (HERE / "capture_status.json").write_text(json.dumps(dict(pytest_exit=int(status), unique_inputs=len(CASES)), indent=2))


if __name__ == "__main__":
    main()
