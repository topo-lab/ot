#!/usr/bin/env python3
"""Pick each side's stopping parameter at matched accuracy.

Reads the grid runs of js_bench.mjs --calibrate, gpu_bench.mjs --calibrate and
py_bench.py --calibrate [--gpu], measures every run with common.py (float64),
and applies the rule in gen.py's protocol: the loosest grid value such that it
and every tighter value meet the target. Writes out/params.json (used by the
timed rounds) and out/calibration.json (every grid point, for RESULTS.md).
"""
import json

import numpy as np

import common as cm

MAN = cm.manifest()
PROTO = MAN["protocol"]


def ours_error(case, measure, res, ref):
    fn, n = case["fn"], case.get("n")
    if fn == "sinkhorn":
        a, C = cm.uniform(n), cm.load(f"C_{n}")
        return cm.plan_stats(cm.plan_from_potentials(a, a, C, res["f"], res["g"], case["reg"]), a, a, C)[measure]
    if fn == "GpuSinkhorn.solve":
        return gpu_stats(case, res)[measure]
    if measure == "div_rel":
        return cm.rel(res["divergence"], ref["divergence"])
    if fn == "sinkhornUnbalanced":
        a, C = cm.uniform(n), cm.load(f"C_{n}")
        P = cm.plan_from_potentials(a, a, C, res["f"], res["g"], case["reg"])
        return cm.l1(P, cm.plan_from_potentials(a, a, C, ref["f"], ref["g"], case["reg"]))
    if fn == "entropicGromovWasserstein":
        return cm.l1(res["plan"], ref["plan"])
    if fn == "barycenter":
        return cm.l1(res["p"], ref["p"])
    raise KeyError(fn)


def gpu_stats(case, res):
    """Plan statistics of GPU potentials (float32) on the float32-rounded points the GPU used."""
    n = case["n"]
    x = cm.load(f"gpu_x_{n}").astype(np.float32).astype(np.float64)
    y = cm.load(f"gpu_y_{n}").astype(np.float32).astype(np.float64)
    a = cm.uniform(n)
    return cm.potentials_stats_blocked(a, a, x, y, np.asarray(res["f"], float), np.asarray(res["g"], float), case["reg"])


def main():
    py = {}
    for side in ("py", "py-mps"):
        p = cm.OUT / "cal" / f"{side}.json"
        if p.exists():
            py[side] = json.loads(p.read_text())["runs"]
    params, table = {}, []
    for case in MAN["cases"]:
        spec = PROTO["calibration"].get(case["fn"])
        if spec is None:
            continue
        measure, target = spec["measure"], spec["target"]
        js = cm.read_cal("js", case["id"])
        ref = js.get("ref") if js else None
        runs = (cm.read_cal("gpu", case["id"]) or {}).get("runs", []) if case["fn"] == "GpuSinkhorn.solve" else (js or {}).get("runs", [])
        if not runs:
            print(f"missing topolab OT calibration for {case['id']}")
            continue
        grid = [r["param"] for r in runs]
        errs = [ours_error(case, measure, r["result"], ref) for r in runs]
        choice, met = cm.choose(grid, errs, target)
        params.setdefault(case["id"], {})[case["ours"][0]] = choice
        iters = [r["result"].get("iterations") for r in runs]
        entry = {"case": case["id"], "side": "ot-wasm", "label": case["ours"][0], "measure": measure, "target": target,
                 "grid": grid, "errors": errs, "ms": [r["ms"] for r in runs], "iterations": iters,
                 "choice": choice, "met": met, "error_at_choice": errs[grid.index(choice)]}
        if ref is not None:
            entry["reference"] = {k: v for k, v in ref.items() if not isinstance(v, (list, np.ndarray))}
        table.append(entry)
        for label in case["py"]:
            if label.startswith("ot.dist"):
                continue
            side = "py-mps" if "MPS" in label else "py"
            rs = [r for r in py.get(side, []) if r["case"] == case["id"] and r["label"] == label]
            if not rs:
                print(f"missing Python calibration for {case['id']} / {label}")
                continue
            grid = [r["param"] for r in rs]
            errs = [r["check"].get(measure) for r in rs]
            choice, met = cm.choose(grid, errs, target)
            if met or not any(r.get("over") for r in rs):
                params[case["id"]][label] = choice  # (size sweep: a grid cut by the cap before the target is not timed)
            table.append({"case": case["id"], "side": side, "label": label, "measure": measure, "target": target,
                          "grid": grid, "errors": errs, "ms": [r["ms"] for r in rs], "capped": [r["capped"] for r in rs],
                          "choice": choice, "met": met, "error_at_choice": errs[grid.index(choice)]})
    (cm.OUT / "params.json").write_text(json.dumps(params, indent=1))
    (cm.OUT / "calibration.json").write_text(json.dumps(table, indent=1, default=float))
    for t in table:
        flag = "" if t["met"] else "  TARGET NOT MET"
        e = t["error_at_choice"]
        print(f"{t['case']:<12} {t['label'][:60]:<60} {t['measure']:<12} choice {t['choice']:<8.0e} "
              f"error {'n/a' if e is None else f'{e:.2e}'} (target {t['target']:.0e}){flag}")


if __name__ == "__main__":
    main()
