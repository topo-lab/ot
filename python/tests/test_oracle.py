"""The Python package against the npm package, case for case.

``oracle/record.mjs`` runs the freshly built ``@topolab/ot`` on generated
inputs and records inputs and results with every double as its bits. Each case
runs here through ``topolab_ot`` and is compared:

* exactly (bit for bit) for the functions whose bits the npm package documents
  as independent of the host (``random_directions``, ``diagram_wasserstein``,
  ``diagram_bottleneck``), for ``emd_verify``'s verdicts, for every integer,
  boolean and string, and for every error (its class and message);
* within the tolerance of the npm package's own tests elsewhere (``TOLERANCE``),
  as the npm docs say that the other ``exp``, ``ln`` and ``pow`` calls use the
  platform's libm and can differ in their last bits between a native build and
  the wasm.

The recording is made at test time (``OT_PY_ORACLE`` names an existing
one); ``OT_PY_NODE`` names the Node binary (default ``node``). Comparison
counts go to ``oracle/out/summary.json``.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

import topolab_ot as ot

HERE = Path(__file__).resolve().parent
OUT = HERE / "oracle" / "out"

FUNCTIONS = {
    "pairwiseCost": "pairwise_cost",
    "sinkhorn": "sinkhorn",
    "sinkhornPlan": "sinkhorn_plan",
    "sinkhornDivergence": "sinkhorn_divergence",
    "sinkhornUnbalanced": "sinkhorn_unbalanced",
    "emd": "emd",
    "emdVerify": "emd_verify",
    "wasserstein1d": "wasserstein_1d",
    "slicedWasserstein": "sliced_wasserstein",
    "randomDirections": "random_directions",
    "barycenter": "barycenter",
    "entropicGromovWasserstein": "entropic_gromov_wasserstein",
    "diagramWasserstein": "diagram_wasserstein",
    "diagramBottleneck": "diagram_bottleneck",
}
# positional arguments of each npm function (the rest is its options object)
POSITIONAL = {
    "pairwiseCost": 2, "sinkhorn": 3, "sinkhornPlan": 6, "sinkhornDivergence": 5, "sinkhornUnbalanced": 3,
    "emd": 3, "emdVerify": 4, "wasserstein1d": 2, "slicedWasserstein": 2, "randomDirections": 2,
    "barycenter": 4, "entropicGromovWasserstein": 4, "diagramWasserstein": 2, "diagramBottleneck": 2,
}
OPTIONS = {
    "maxIter": "max_iter", "epsilonScaling": "epsilon_scaling", "regM": "reg_m", "maxPivots": "max_pivots",
    "innerMaxIter": "inner_max_iter", "initialPlan": "initial_plan", "internalP": "internal_p",
}
INTEGER_OPTIONS = {"max_iter", "max_pivots", "inner_max_iter", "seed"}
FIELDS = {"transportCost": "transport_cost", "dualValue": "dual_value", "marginalError": "marginal_error", "costXY": "cost_xy", "costXX": "cost_xx", "costYY": "cost_yy"}
# |python - npm| <= tol * max(1, |npm|), the bounds of the npm package's tests
# (packages/ot-wasm/test/fixtures.test.mjs, crates/ot-core/tests/oracle.rs)
TOLERANCE = {
    "pairwiseCost": 1e-11,
    "sinkhorn": 1e-8,
    "sinkhornPlan": 1e-8,
    "sinkhornDivergence": 1e-8,
    "sinkhornUnbalanced": 1e-8,
    "emd": 1e-9,
    "wasserstein1d": 1e-10,
    "slicedWasserstein": 1e-10,
    "barycenter": 1e-7,
    "entropicGromovWasserstein": 1e-8,
}
EXACT = {"randomDirections", "diagramWasserstein", "diagramBottleneck", "emdVerify"}
ERRORS = {"RangeError": ValueError, "TypeError": TypeError, "Error": RuntimeError}


METHODS = {"sinkhornKnopp": "sinkhorn_knopp", "sinkhornStabilized": "sinkhorn_stabilized"}


def python_message(message: str) -> str:
    """An npm message with this package's names."""
    for npm, py in {**FUNCTIONS, **OPTIONS, **METHODS}.items():
        message = re.sub(rf"\b{npm}\b", py, message)
    for c in "xy":
        message = message.replace(f"{c}.coords", c).replace(f"{c}.d ", f"{c}.shape[1] ").replace(f"{c}.d (", f"{c}.shape[1] (")
    return message


def _record() -> Path:
    given = os.environ.get("OT_PY_ORACLE")
    if given:
        return Path(given)
    target = OUT / "cases.json"
    node = os.environ.get("OT_PY_NODE", "node")
    subprocess.run([node, str(HERE / "oracle" / "record.mjs"), str(target)], check=True)
    return target


RECORDING = json.loads(_record().read_text())
CASES = RECORDING["cases"]
STATS = {"cases": len(CASES), "exact": 0, "exact_bitwise": 0, "tolerance": 0, "tolerance_bitwise": 0, "errors": 0}
BY_FUNCTION: dict[str, dict[str, int]] = {}


def f64(h: str) -> float:
    return struct.unpack(">d", bytes.fromhex(h))[0]


def decode(v):
    if isinstance(v, dict):
        if "num" in v:
            return f64(v["num"])
        if "f64" in v:
            arr = np.array([f64(h) for h in v["f64"]], dtype=np.float64)
            return arr.reshape(v["shape"]) if "shape" in v else arr
        if "cloud" in v:
            return np.array([f64(h) for h in v["cloud"]], dtype=np.float64).reshape(-1, v["d"])
        if "u32" in v:
            return np.array(v["u32"], dtype=np.uint32)
        if "i32" in v:
            return np.array(v["i32"], dtype=np.int32)
        if "obj" in v:
            return {k: decode(x) for k, x in v["obj"].items() if x != {"undef": True}}
    return v


def integral(x):
    return int(x) if isinstance(x, float) and math.isfinite(x) and x.is_integer() else x


def call(case):
    fn = case["fn"]
    args = [decode(a) for a in case["args"]]
    k = POSITIONAL[fn]
    positional, opts = args[:k], (args[k] if len(args) > k else {})
    kwargs = {OPTIONS.get(key, key): value for key, value in (opts or {}).items()}
    if isinstance(kwargs.get("method"), str):
        kwargs["method"] = METHODS.get(kwargs["method"], kwargs["method"])
    for key in INTEGER_OPTIONS & kwargs.keys():
        kwargs[key] = integral(kwargs[key])
    if fn == "barycenter":
        hists, _n, M, weights = positional
        positional = [hists, M, weights]
    if fn == "randomDirections":
        positional = [integral(x) for x in positional]
    return getattr(ot, FUNCTIONS[fn])(*positional, **kwargs)


def same(x: float, y: float) -> bool:
    return (math.isnan(x) and math.isnan(y)) or x == y


def compare(fn: str, field: str, got, want) -> None:
    """``got`` (Python) against ``want`` (npm), exactly or within the tolerance of ``fn``."""
    stats = BY_FUNCTION.setdefault(fn, {"exact": 0, "tolerance": 0, "bitwise": 0})
    if isinstance(want, bool) or isinstance(want, str):
        STATS["exact"] += 1
        STATS["exact_bitwise"] += 1
        stats["exact"] += 1
        stats["bitwise"] += 1
        assert got == want, field
        return
    exact = fn in EXACT or field in {"iterations", "pivots", "support", "matching", "converged"}
    g = np.asarray(got, dtype=np.float64).reshape(-1)
    w = np.asarray(want, dtype=np.float64).reshape(-1)
    assert g.shape == w.shape, f"{field}: shape {g.shape} vs {w.shape}"
    # the same bits, every NaN counting as one value
    bitwise = bool(np.array_equal(np.where(np.isnan(g), np.nan, g).view(np.uint64), np.where(np.isnan(w), np.nan, w).view(np.uint64)))
    stats["bitwise"] += bitwise
    if exact:
        STATS["exact"] += 1
        STATS["exact_bitwise"] += bitwise
        stats["exact"] += 1
        assert bitwise, f"{field}: {g} vs {w}"
        return
    STATS["tolerance"] += 1
    STATS["tolerance_bitwise"] += bitwise
    stats["tolerance"] += 1
    tol = TOLERANCE[fn]
    for i, (a, b) in enumerate(zip(g, w)):
        if not math.isfinite(b) or not math.isfinite(a):
            assert same(a, b), f"{field}[{i}]: {a} vs {b}"
        else:
            assert abs(a - b) <= tol * max(1.0, abs(b)), f"{field}[{i}]: {a!r} vs {b!r} (tol {tol})"


@pytest.mark.parametrize("case", CASES, ids=[f"{i}-{c['fn']}-{c['note'] or 'case'}" for i, c in enumerate(CASES)])
def test_case(case):
    fn = case["fn"]
    if "error" in case["out"]:
        err = case["out"]["error"]
        assert err["code"] is None, "no TOO_LARGE in the recording"
        with pytest.raises(ERRORS[err["name"]]) as info:
            call(case)
        assert type(info.value) is ERRORS[err["name"]]
        assert str(info.value) == python_message(err["message"])
        STATS["errors"] += 1
        return
    got = call(case)
    want = decode(case["out"]["value"])
    if isinstance(want, dict):
        for key, value in want.items():
            compare(fn, key, getattr(got, FIELDS.get(key, key)), value)
    else:
        compare(fn, "value", got, want)


def test_every_function_is_recorded():
    assert {c["fn"] for c in CASES} == set(FUNCTIONS)
    for fn in FUNCTIONS:
        assert any("error" in c["out"] for c in CASES if c["fn"] == fn), fn


@pytest.fixture(scope="module", autouse=True)
def summary():
    yield
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({**STATS, "by_function": BY_FUNCTION}, indent=1))
