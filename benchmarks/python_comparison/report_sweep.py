#!/usr/bin/env python3
"""Write results/sweep.json and SWEEP.md from the size sweep (OTB_SET=sweep, out_sweep/).

For every function, every pairing of an ot-wasm call with a Python
counterpart (the rows of gen_sweep.py), and every size: the median and
minimum per-call time on each side over all rounds, the ratio of the medians
(Python ÷ ot-wasm: above 1, ot-wasm is faster), the matched-accuracy
parameters, and where the ratio crosses 1.

    OTB_SET=sweep python report_sweep.py
    OTB_SET=sweep OTB_BEFORE=results/sweep_e10e65f.json python report_sweep.py   # adds an earlier build's medians
    OTB_SET=sweep OTB_KEEP=results/sweep_bcd2924.json python report_sweep.py     # functions not timed in this run keep that run's points

With OTB_KEEP, the functions this run timed (any case of the function in out_sweep/timings.jsonl) are reported
from this run and every other function keeps its points from the given earlier run, which SWEEP.md then names.
"""
import datetime
import json
import os
import subprocess
import sys

import numpy as np

import common as cm

if cm.SET != "sweep":
    sys.exit("run with OTB_SET=sweep (the size sweep lives in data_sweep/ and out_sweep/)")
MAN = cm.manifest()
PROTO = MAN["protocol"]
RESULTS = cm.HERE / "results"


def read_timings():
    times, over, env, loads, rounds = {}, set(), {}, [], set()
    for line in (cm.OUT / "timings.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["side"], r["case"], r["label"])
        times.setdefault(key, []).extend(r["times_ms"])
        if r.get("over"):
            over.add(key)
        env.setdefault(r["side"], r.get("env"))
        rounds.add(r["round"])
        if r.get("load"):
            loads.append(r["load"][0])
    return times, over, env, loads, sorted(rounds)


def build_label():
    """OTB_BUILD names the measured build; else the checkout's commit, flagged when the library sources differ from it."""
    if os.environ.get("OTB_BUILD"):
        return os.environ["OTB_BUILD"]
    git = lambda *a: subprocess.run(["git", *a], cwd=cm.HERE, capture_output=True, text=True).stdout.strip()
    head = git("rev-parse", "--short", "HEAD") or "unknown"
    dirty = git("status", "--porcelain", "--", "../../crates", "../../packages", "../../scripts")
    return head + (" with uncommitted library changes" if dirty else "")


BUILD = build_label()
BEFORE = json.loads((cm.HERE / os.environ["OTB_BEFORE"]).read_text()) if os.environ.get("OTB_BEFORE") else None
KEEP = json.loads((cm.HERE / os.environ["OTB_KEEP"]).read_text()) if os.environ.get("OTB_KEEP") else None


def before_point(fn, series, our, py, case):
    """The same (function, counterpart, size) point in the OTB_BEFORE run, if any."""
    for s in (BEFORE or {}).get("series", []):
        if (s["function"], s["series"], s["ours"], s["python"]) == (fn, series, our, py):
            for pt in s["points"]:
                if pt["case"] == case:
                    return pt
    return None


TIMES, OVER, ENV, LOADS, ROUNDS = read_timings()
for _side, _env in (KEEP or {}).get("env", {}).items():
    ENV.setdefault(_side, _env)  # sides this run did not time (the GPU ones): the kept run's versions
CASE_FN = {c["id"]: c["fn"] for c in MAN["cases"]}
TIMED = sorted({CASE_FN[case] for (_, case, _) in TIMES if case in CASE_FN})
CAL = {}
if (cm.OUT / "calibration.json").exists():
    for t in json.loads((cm.OUT / "calibration.json").read_text()):
        CAL[(t["case"], t["label"])] = t


def side_of(case, label, ours):
    if ours:
        return "gpu-js" if case.get("gpu") else "js"
    return "py-mps" if "MPS" in label else "py"


def stats(case, label, ours):
    key = (side_of(case, label, ours), case["id"], label)
    t = TIMES.get(key)
    if not t:
        return {"median_ms": None, "min_ms": None, "over_cap": key in OVER or None}
    return {"median_ms": float(np.median(t)), "min_ms": float(min(t)), "samples": len(t), "over_cap": key in OVER}


def param(case, label):
    t = CAL.get((case["id"], label))
    if t is None:
        return None
    return {"value": t["choice"], "error": t["error_at_choice"], "met": t["met"], "measure": t["measure"], "target": t["target"]}


def series_key(case):
    return (case["fn"], case.get("series", ""))


def build():
    groups = {}
    for case in MAN["cases"]:
        if KEEP and case["fn"] not in TIMED:
            continue
        for our, py in case["rows"]:
            if py is None:
                continue
            g = groups.setdefault(series_key(case), {}).setdefault((our, py), [])
            o, p = stats(case, our, True), stats(case, py, False)
            ratio = p["median_ms"] / o["median_ms"] if o["median_ms"] and p["median_ms"] and not p["over_cap"] else None
            rmin = p["min_ms"] / o["min_ms"] if o["min_ms"] and p["min_ms"] and not p["over_cap"] else None
            pt = {"case": case["id"], "size": case["size"], "n": case.get("n"), "ours": o, "python": p,
                  "ratio_median": ratio, "ratio_min": rmin,
                  "ours_param": param(case, case["ours"][0]), "python_param": param(case, py)}
            b = before_point(case["fn"], case.get("series", ""), our, py, case["id"])
            if b is not None:
                pt["before"] = {"ours_median_ms": b["ours"]["median_ms"], "python_median_ms": b["python"]["median_ms"],
                                "ratio_median": b["ratio_median"]}
            g.append(pt)
    out = []
    for (fn, series), pairs in groups.items():
        for (our, py), points in pairs.items():
            losses = [pt["size"] for pt in points if pt["ratio_median"] is not None and pt["ratio_median"] < 1]
            out.append({"function": fn, "series": series, "ours": our, "python": py, "points": points,
                        "losses": losses, "crossover": crossover(points)})
    if KEEP:
        # functions this run did not time: the earlier run's series, in manifest order
        order = list(dict.fromkeys(series_key(c) for c in MAN["cases"]))
        kept = [s for s in KEEP["series"] if s["function"] not in TIMED]
        out += kept
        out.sort(key=lambda s: order.index((s["function"], s["series"])) if (s["function"], s["series"]) in order else len(order))
    return out


def crossover(points):
    """Sizes where the median ratio changes side of 1, as 'between A and B'."""
    xs = [(pt["size"], pt["ratio_median"]) for pt in points if pt["ratio_median"] is not None]
    out = []
    for (s0, r0), (s1, r1) in zip(xs, xs[1:]):
        if (r0 < 1) != (r1 < 1):
            out.append(f"{'ot-wasm faster' if r1 >= 1 else 'Python faster'} from between {s0} and {s1}")
    return out


def fmt(v):
    if v is None:
        return "—"
    if v >= 100:
        return f"{v:,.0f}"
    if v >= 1:
        return f"{v:.3g}"
    if v >= 1e-3:
        return f"{v:.3g}"
    return f"{v:.2e}"


def ratio_cell(r, over):
    if over:
        return "Python over cap"
    if r is None:
        return "—"
    s = f"{r:.3g}" if r < 100 else f"{r:,.0f}"
    return f"**{s}**" if r < 1 else s


def env_lines():
    out = []
    js, py, mps, gpu = ENV.get("js"), ENV.get("py"), ENV.get("py-mps"), ENV.get("gpu-js")
    if js:
        built = f"{BUILD} for {', '.join(f'`{f}`' for f in TIMED)} and from {KEEP['build']} for the rest" if KEEP else BUILD
        out.append(f"- ot-wasm {js['otWasm']} built from {built} (release wasm), Node {js['node']} (V8 {js['v8']}), single thread")
    if gpu:
        out.append(f"- GPU: headless Chrome, WebGPU adapter \"{gpu.get('gpu', '?')}\", WGSL f32")
    if py:
        out.append(f"- Python {py['python']}: NumPy {py['numpy']}, SciPy {py['scipy']}, POT {py['pot']}, GUDHI {py['gudhi']}, "
                   f"persim {py['persim']}; numeric threads = {py['threads']}")
    if mps:
        out.append(f"- torch {mps['torch']} with the MPS backend (float32)")
    if LOADS:
        which = "this run's results were" if KEEP else "each result was"
        out.append(f"- 1-minute load average when {which} recorded: {min(LOADS):.0f} to {max(LOADS):.0f}, "
                   f"median {float(np.median(LOADS)):.0f}, on 24 cores (other jobs were running)")
    return "\n".join(out)


def markdown(data):
    by_fn = {}
    for s in data:
        by_fn.setdefault((s["function"], s["series"]), []).append(s)
    losses = [(s, pt) for s in data for pt in s["points"] if pt["ratio_median"] is not None and pt["ratio_median"] < 1]
    over = [(s, pt) for s in data for pt in s["points"] if pt["python"].get("over_cap")]
    pairs = sum(1 for s in data for pt in s["points"] if pt["ratio_median"] is not None)
    lines = [
        "# ot-wasm vs Python libraries: size sweep",
        "",
        f"Every function of the comparison in `RESULTS.md` at six or more roughly log-spaced sizes, from 8 "
        f"(where the fixed cost of a call dominates) up to the sizes of `RESULTS.md` or beyond. Generated by "
        f"`report_sweep.py` on {datetime.date.today().isoformat()} from {len(ROUNDS)} alternating rounds; the "
        f"numbers are also in `results/sweep.json`.",
        "",
        f"**ratio** = Python median ÷ ot-wasm median per call (above 1, ot-wasm is faster; bold below 1). "
        f"ot-wasm is faster in {pairs - len(losses)} of the {pairs} timed (function, counterpart, size) points.",
    ]
    if KEEP:
        lines += ["", f"This run timed {', '.join(f'`{f}`' for f in TIMED)} on {BUILD} ({len(ROUNDS)} alternating rounds); "
                  f"every other function keeps its points from the {KEEP['build']} run of {KEEP['generated']} "
                  f"(`{os.environ['OTB_KEEP']}`), measured with the same protocol on the same machine."]
    lines += [
        "",
        "## Machine and versions",
        "",
        "- Apple M2 Ultra, macOS; CPU timings single-threaded on both sides",
        env_lines(),
        "",
        "## Protocol",
        "",
        "- Inputs from `gen_sweep.py` (float64, seed 20261006), read by both sides; uniform weights unless stated.",
        "- The protocol of `RESULTS.md`, at every size: only the library call is timed, through the public TypeScript "
        "API and the listed Python function; one untimed call first, then untimed calls until 50 ms have passed (V8 "
        "compiles wasm and JS in tiers, and a short call reaches the optimised tier only after thousands of calls: "
        "`emd` at n = 8 takes 9 µs cold and 1.2 µs warm); then 30 samples when a sample takes under 33 ms, "
        "down to 3 at 0.33 s, 2 above 1 s, 1 above 5 s. A call under 1 ms is timed in batches of k calls (k times the "
        "fastest of three single calls ≥ 1 ms) and a sample is the batch time ÷ k, on both sides alike; each GPU call "
        "completes before the next (ot-wasm awaits it, torch synchronizes the MPS stream).",
        f"- Matched accuracy at every size: each side's stopping parameter is calibrated per size on the grids of "
        f"`RESULTS.md` (`calibrate.py`; a Python grid stops at the first value that meets the target, the value the "
        f"rule picks). The chosen values are in `results/sweep.json` (`ours_param`, `python_param`).",
        f"- Cap: a call whose first run takes longer than {PROTO['cap_s']:.0f} s is recorded once and not repeated, "
        f"and a calibration grid stops there; a Python counterpart over the cap at a size shows \"Python over cap\".",
        "- Single thread on both sides (Python sets OMP/OpenBLAS/MKL/vecLib/NumExpr to one thread before NumPy loads; "
        "torch MPS for the GPU rows).",
        "",
        "## Where ot-wasm is not faster",
        "",
    ]
    if not losses:
        lines.append("Nowhere in this run.")
    for s, pt in sorted(losses, key=lambda x: (x[0]["function"], x[0]["python"], x[1]["n"] or 0)):
        lines.append(f"- `{s['ours']}` vs `{s['python']}`, {pt['size']}: ratio {pt['ratio_median']:.3g} "
                     f"(ot-wasm {fmt(pt['ours']['median_ms'])} ms, Python {fmt(pt['python']['median_ms'])} ms)")
    if over:
        lines += ["", "Python counterparts over the cap (not timed): " +
                  "; ".join(f"`{s['python']}` at {pt['size']}" for s, pt in over)]
    if BEFORE:
        was = [(s, pt) for s in data for pt in s["points"]
               if pt.get("before") and pt["before"]["ratio_median"] is not None and pt["before"]["ratio_median"] < 1]
        lines += ["", f"## Since {BEFORE['build']}", "",
                  f"The points where ot-wasm was not faster on {BEFORE['build']} ({BEFORE['generated']}, "
                  f"`{os.environ['OTB_BEFORE']}`), then and now (ratio = Python median ÷ ot-wasm median; "
                  f"both runs measure both sides):", "",
                  "| function | counterpart | size | ot-wasm then | ot-wasm now | ratio then | ratio now |", "|---|---|---|---|---|---|---|"]
        for s, pt in sorted(was, key=lambda x: (x[0]["function"], x[0]["python"], x[1]["n"] or 0)):
            b = pt["before"]
            lines.append(f"| `{s['ours']}` | `{s['python']}` | {pt['size']} | {fmt(b['ours_median_ms'])} | "
                         f"{fmt(pt['ours']['median_ms'])} | {b['ratio_median']:.3g} | "
                         f"{ratio_cell(pt['ratio_median'], pt['python'].get('over_cap'))} |")
    lines += ["", "## Results by function", "",
              "Medians per call in milliseconds; ratio = Python median ÷ ot-wasm median." +
              (f" \"then\" is the ot-wasm median of the {BEFORE['build']} run." if BEFORE else ""), ""]
    for (fn, series), group in by_fn.items():
        title = f"### {fn}" + (f" ({series})" if series else "")
        lines += [title, ""]
        ours_labels = list(dict.fromkeys(s["ours"] for s in group))
        for our in ours_labels:
            sub = [s for s in group if s["ours"] == our]
            then = BEFORE and any(pt.get("before") for pt in sub[0]["points"])
            head = ["size", f"`{our}`"] + ([f"then ({BEFORE['build']})"] if then else []) + \
                [h for s in sub for h in (f"`{s['python']}`", "ratio")]
            lines.append("| " + " | ".join(h.replace("|", "\\|") for h in head) + " |")
            lines.append("|" + "---|" * len(head))
            for k, pt in enumerate(sub[0]["points"]):
                row = [pt["size"], fmt(pt["ours"]["median_ms"])]
                if then:
                    row.append(fmt(pt["before"]["ours_median_ms"]) if pt.get("before") else "—")
                for s in sub:
                    q = s["points"][k]
                    row += [fmt(q["python"]["median_ms"]) if not q["python"].get("over_cap") else "> cap",
                            ratio_cell(q["ratio_median"], q["python"].get("over_cap"))]
                lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
            cross = [f"`{s['python']}`: {', '.join(s['crossover'])}" for s in sub if s["crossover"]]
            if cross:
                lines += ["", "Crossover: " + "; ".join(cross) + "."]
            lines.append("")
    lines += ["## Reproduce", "", "```sh", "# from the repository root",
              "scripts/build_wasm.sh && (cd packages/ot-wasm && npm ci && npm run build:ts)",
              "cd benchmarks/python_comparison",
              "PY=~/anaconda3/envs/AI/bin/python ROUNDS=3 ./run_sweep.sh   # gen_sweep → calibrate → rounds → report_sweep",
              "OTB_SET=sweep OTB_BEFORE=results/sweep_e10e65f.json $PY report_sweep.py   # with an earlier run's medians",
              "OTB_SET=sweep OTB_KEEP=results/sweep_d56320f.json $PY report_sweep.py     # after timing some functions only (--only)",
              "```", "",
              "Inputs and raw outputs go to `data_sweep/` and `out_sweep/` (git-ignored); this file and "
              "`results/sweep.json` are regenerated by `report_sweep.py`. `results/sweep_e10e65f.json` is the same "
              "sweep on e10e65f (the solvers before the size-sweep work), run with this protocol; "
              "`results/sweep_d56320f.json` the full sweep on d56320f."]
    return "\n".join(lines) + "\n"


def main():
    data = build()
    RESULTS.mkdir(exist_ok=True)
    doc = {"generated": datetime.date.today().isoformat(), "build": BUILD, "rounds": len(ROUNDS), "env": ENV,
           "load_average": {"min": min(LOADS), "median": float(np.median(LOADS)), "max": max(LOADS)} if LOADS else None,
           "protocol": {"cap_s": PROTO["cap_s"], "calibration": PROTO["calibration"], "reference_tol": PROTO["reference_tol"],
                        "sizes": PROTO["sizes"]},
           "series": data}
    (RESULTS / "sweep.json").write_text(json.dumps(doc, indent=1, default=float, ensure_ascii=False))
    (cm.HERE / "SWEEP.md").write_text(markdown(data))
    n_loss = sum(len(s["losses"]) for s in data)
    print(f"wrote results/sweep.json and SWEEP.md: {len(data)} pairings, {n_loss} (pairing, size) points where ot-wasm is not faster")


if __name__ == "__main__":
    main()
