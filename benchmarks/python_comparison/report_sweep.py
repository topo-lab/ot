#!/usr/bin/env python3
"""Write results/sweep.json and SWEEP.md from the size sweep (OTB_SET=sweep, out_sweep/).

For every function, every pairing of a topolab OT call with a Python
counterpart (the rows of gen_sweep.py), and every size: the median and
minimum per-call time on each side over all rounds, the ratio of the medians
(Python ÷ topolab OT: above 1, topolab OT is faster), the matched-accuracy
parameters, and where the ratio crosses 1.

    OTB_SET=sweep python report_sweep.py
    OTB_SET=sweep OTB_BEFORE=results/sweep_e10e65f.json python report_sweep.py   # adds an earlier build's medians

A partial re-run (run_sweep.sh with ONLY=...) keeps the other points of an
earlier report: OTB_KEEP=<earlier sweep.json> copies every point this run did
not time, with its "then" (OTB_KEEP_BEFORE names that earlier comparison's
build when the file does not record it), and the report says which rows come
from which run.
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
KEEP_BEFORE = (KEEP or {}).get("before") or os.environ.get("OTB_KEEP_BEFORE")


def kept_point(fn, series, our, py, case):
    """The same point in the OTB_KEEP report, for a point this run did not time."""
    for s in (KEEP or {}).get("series", []):
        if (s["function"], s["series"], s["ours"], s["python"]) == (fn, series, our, py):
            for pt in s["points"]:
                if pt["case"] == case:
                    pt = dict(pt, kept=True)
                    if pt.get("before"):
                        pt["before"] = dict(pt["before"], build=pt["before"].get("build") or KEEP_BEFORE)
                    return pt
    return None


def before_point(fn, series, our, py, case):
    """The same (function, counterpart, size) point in the OTB_BEFORE run, if any."""
    for s in (BEFORE or {}).get("series", []):
        if (s["function"], s["series"], s["ours"], s["python"]) == (fn, series, our, py):
            for pt in s["points"]:
                if pt["case"] == case:
                    return pt
    return None


TIMES, OVER, ENV, LOADS, ROUNDS = read_timings()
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
        for our, py in case["rows"]:
            if py is None:
                continue
            g = groups.setdefault(series_key(case), {}).setdefault((our, py), [])
            o, p = stats(case, our, True), stats(case, py, False)
            if o["median_ms"] is None and p["median_ms"] is None and not p["over_cap"] and KEEP:
                k = kept_point(case["fn"], case.get("series", ""), our, py, case["id"])
                if k is not None:
                    g.append(k)
                    continue
            ratio = p["median_ms"] / o["median_ms"] if o["median_ms"] and p["median_ms"] and not p["over_cap"] else None
            rmin = p["min_ms"] / o["min_ms"] if o["min_ms"] and p["min_ms"] and not p["over_cap"] else None
            pt = {"case": case["id"], "size": case["size"], "n": case.get("n"), "ours": o, "python": p,
                  "ratio_median": ratio, "ratio_min": rmin,
                  "ours_param": param(case, case["ours"][0]), "python_param": param(case, py)}
            b = before_point(case["fn"], case.get("series", ""), our, py, case["id"])
            if b is not None:
                # a point the OTB_BEFORE report had kept from an earlier run was measured on that run's build
                pt["before"] = {"ours_median_ms": b["ours"]["median_ms"], "python_median_ms": b["python"]["median_ms"],
                                "ratio_median": b["ratio_median"],
                                "build": BEFORE["kept"]["build"] if b.get("kept") and BEFORE.get("kept") else BEFORE["build"]}
            g.append(pt)
    out = []
    for (fn, series), pairs in groups.items():
        for (our, py), points in pairs.items():
            losses = [pt["size"] for pt in points if pt["ratio_median"] is not None and pt["ratio_median"] < 1]
            out.append({"function": fn, "series": series, "ours": our, "python": py, "points": points,
                        "losses": losses, "crossover": crossover(points)})
    return out


def crossover(points):
    """Sizes where the median ratio changes side of 1, as 'between A and B'."""
    xs = [(pt["size"], pt["ratio_median"]) for pt in points if pt["ratio_median"] is not None]
    out = []
    for (s0, r0), (s1, r1) in zip(xs, xs[1:]):
        if (r0 < 1) != (r1 < 1):
            out.append(f"{'topolab OT faster' if r1 >= 1 else 'Python faster'} from between {s0} and {s1}")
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


def env_lines(env=None, loads=None, build=None):
    env = ENV if env is None else env
    loads = LOADS if loads is None else loads
    build = BUILD if build is None else build
    out = []
    js, py, mps, gpu = env.get("js"), env.get("py"), env.get("py-mps"), env.get("gpu-js")
    if js:
        out.append(f"- topolab OT {js['otWasm']} built from {build} (release wasm), Node {js['node']} (V8 {js['v8']}), single thread")
    if gpu:
        out.append(f"- GPU: headless Chrome ({chrome(gpu)}), WebGPU adapter \"{gpu.get('gpu', '?')}\", WGSL f32"
                   + ("" if js else f"; topolab OT built from {build}"))
    if py:
        out.append(f"- Python {py['python']}: NumPy {py['numpy']}, SciPy {py['scipy']}, POT {py['pot']}, GUDHI {py['gudhi']}, "
                   f"persim {py['persim']}; numeric threads = {py['threads']}")
    if mps:
        out.append(f"- torch {mps['torch']} with the MPS backend (float32)")
    if loads:
        lo, med, hi = (loads["min"], loads["median"], loads["max"]) if isinstance(loads, dict) else \
            (min(loads), float(np.median(loads)), max(loads))
        out.append(f"- 1-minute load average when each result was recorded: {lo:.0f} to {hi:.0f}, "
                   f"median {med:.0f}, on 24 cores (other jobs were running)")
    return "\n".join(out)


def chrome(gpu_env):
    ua = gpu_env.get("userAgent", "")
    return ua[ua.index("Chrome/"):].split()[0].replace("/", " ") if "Chrome/" in ua else "version unknown"


def measured_functions(data):
    return sorted({s["function"] for s in data for pt in s["points"] if not pt.get("kept")})


def markdown(data):
    by_fn = {}
    for s in data:
        by_fn.setdefault((s["function"], s["series"]), []).append(s)
    losses = [(s, pt) for s in data for pt in s["points"] if pt["ratio_median"] is not None and pt["ratio_median"] < 1]
    over = [(s, pt) for s in data for pt in s["points"] if pt["python"].get("over_cap")]
    pairs = sum(1 for s in data for pt in s["points"] if pt["ratio_median"] is not None)
    lines = [
        "# topolab OT vs Python libraries: size sweep",
        "",
        "> **Status.** An in-repo measurement, made before the pipeline benchmark's rule of comparing with the fastest",
        '> measured configuration of every other package, and not independently reviewed. It is history, not a current',
        "> claim: the reviewed results are the pipeline benchmark report's Stage S and Stage M, summarised in the README",
        "> (Speed). The ratios below compare with the competitor's settings of the day, which were not always its fastest.",
        "",
        f"Every function of the comparison in `RESULTS.md` at six or more roughly log-spaced sizes, from 8 "
        f"(where the fixed cost of a call dominates) up to the sizes of `RESULTS.md` or beyond. Generated by "
        f"`report_sweep.py` on {datetime.date.today().isoformat()} from {len(ROUNDS)} alternating rounds; the "
        f"numbers are also in `results/sweep.json`." + (
            f" Only the rows of {', '.join(f'`{f}`' for f in measured_functions(data))} were measured in this "
            f"run (build {BUILD}); every other row is that of the run of {KEEP['generated']} on {KEEP['build']}, "
            f"not re-measured." if KEEP else ""),
        "",
        f"**ratio** = Python median ÷ topolab OT median per call (above 1, topolab OT is faster; bold below 1). "
        f"topolab OT is faster in {pairs - len(losses)} of the {pairs} timed (function, counterpart, size) points.",
        "",
        "## Machine and versions",
        "",
        "- Apple M2 Ultra, macOS; CPU timings single-threaded on both sides",
        env_lines(),
        *([f"- The rows from the run of {KEEP['generated']} ({KEEP['build']}):",
           "  " + env_lines(KEEP.get("env") or {}, KEEP.get("load_average"), KEEP["build"]).replace("\n", "\n  ")]
          if KEEP else []),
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
        "completes before the next (topolab OT awaits it, torch synchronizes the MPS stream).",
        f"- Matched accuracy at every size: each side's stopping parameter is calibrated per size on the grids of "
        f"`RESULTS.md` (`calibrate.py`; a Python grid stops at the first value that meets the target, the value the "
        f"rule picks). The chosen values are in `results/sweep.json` (`ours_param`, `python_param`).",
        f"- Cap: a call whose first run takes longer than {PROTO['cap_s']:.0f} s is recorded once and not repeated, "
        f"and a calibration grid stops there; a Python counterpart over the cap at a size shows \"Python over cap\".",
        "- Single thread on both sides (Python sets OMP/OpenBLAS/MKL/vecLib/NumExpr to one thread before NumPy loads; "
        "torch MPS for the GPU rows).",
        "",
        "## Where topolab OT is not faster",
        "",
    ]
    if not losses:
        lines.append("Nowhere in this run.")
    for s, pt in sorted(losses, key=lambda x: (x[0]["function"], x[0]["python"], x[1]["n"] or 0)):
        lines.append(f"- `{s['ours']}` vs `{s['python']}`, {pt['size']}: ratio {pt['ratio_median']:.3g} "
                     f"(topolab OT {fmt(pt['ours']['median_ms'])} ms, Python {fmt(pt['python']['median_ms'])} ms)")
    if over:
        lines += ["", "Python counterparts over the cap (not timed): " +
                  "; ".join(f"`{s['python']}` at {pt['size']}" for s, pt in over)]
    befores = sorted({pt["before"]["build"] for s in data for pt in s["points"] if pt.get("before") and pt["before"].get("build")})
    for build in befores:
        was = [(s, pt) for s in data for pt in s["points"] if pt.get("before") and pt["before"].get("build") == build
               and pt["before"]["ratio_median"] is not None and pt["before"]["ratio_median"] < 1]
        if not was:  # nothing was slower on that build: no section
            continue
        if BEFORE and build == BEFORE["build"]:
            what = f"{BEFORE['build']} ({BEFORE['generated']}, `{os.environ['OTB_BEFORE']}`)"
        elif BEFORE and BEFORE.get("kept") and build == BEFORE["kept"]["build"]:
            what = (f"{build} ({BEFORE['kept']['generated']}; the rows `{os.environ['OTB_BEFORE']}` kept from "
                    f"that run)")
        else:
            what = f"{build} (the comparison in the run of {KEEP['generated']})"
        lines += ["", f"## Since {build}", "",
                  f"The points where topolab OT was not faster on {what}, then and now (ratio = Python median ÷ "
                  f"topolab OT median; both runs measure both sides):", "",
                  "| function | counterpart | size | topolab OT then | topolab OT now | ratio then | ratio now |", "|---|---|---|---|---|---|---|"]
        for s, pt in sorted(was, key=lambda x: (x[0]["function"], x[0]["python"], x[1]["n"] or 0)):
            b = pt["before"]
            lines.append(f"| `{s['ours']}` | `{s['python']}` | {pt['size']} | {fmt(b['ours_median_ms'])} | "
                         f"{fmt(pt['ours']['median_ms'])} | {b['ratio_median']:.3g} | "
                         f"{ratio_cell(pt['ratio_median'], pt['python'].get('over_cap'))} |")
    lines += ["", "## Results by function", "",
              "Medians per call in milliseconds; ratio = Python median ÷ topolab OT median." +
              (" \"then\" is the topolab OT median of the build named in the column, measured with both sides "
               "in that earlier run." if befores else ""), ""]
    for (fn, series), group in by_fn.items():
        title = f"### {fn}" + (f" ({series})" if series else "")
        lines += [title, ""]
        ours_labels = list(dict.fromkeys(s["ours"] for s in group))
        for our in ours_labels:
            sub = [s for s in group if s["ours"] == our]
            builds = sorted({pt["before"]["build"] for pt in sub[0]["points"] if pt.get("before") and pt["before"].get("build")})
            then = bool(builds)
            head = ["size", f"`{our}`"] + ([f"then ({', '.join(builds)})"] if then else []) + \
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
              "PY=/path/to/python ROUNDS=3 ./run_sweep.sh   # gen_sweep → calibrate → rounds → report_sweep",
              "OTB_SET=sweep OTB_BEFORE=results/sweep_e10e65f.json $PY report_sweep.py   # with an earlier run's medians",
              "# a partial re-run (ONLY=...) merged into the full report:",
              "# OTB_SET=sweep OTB_BEFORE=<that build's sweep json> OTB_KEEP=<earlier sweep.json> $PY report_sweep.py",
              "```", "",
              "Inputs and raw outputs go to `data_sweep/` and `out_sweep/` (git-ignored); this file and "
              "`results/sweep.json` are regenerated by `report_sweep.py`. `results/sweep_e10e65f.json` is the same "
              "sweep on e10e65f (the solvers before the size-sweep work), run with this protocol."]
    return "\n".join(lines) + "\n"


def main():
    data = build()
    RESULTS.mkdir(exist_ok=True)
    doc = {"generated": datetime.date.today().isoformat(), "build": BUILD, "rounds": len(ROUNDS), "env": ENV,
           "load_average": {"min": min(LOADS), "median": float(np.median(LOADS)), "max": max(LOADS)} if LOADS else None,
           "before": BEFORE["build"] if BEFORE else None,
           "kept": {k: KEEP.get(k) for k in ("generated", "build", "rounds", "env", "load_average")} if KEEP else None,
           "protocol": {"cap_s": PROTO["cap_s"], "calibration": PROTO["calibration"], "reference_tol": PROTO["reference_tol"],
                        "sizes": PROTO["sizes"]},
           "series": data}
    (RESULTS / "sweep.json").write_text(json.dumps(doc, indent=1, default=float, ensure_ascii=False))
    (cm.HERE / "SWEEP.md").write_text(markdown(data))
    n_loss = sum(len(s["losses"]) for s in data)
    print(f"wrote results/sweep.json and SWEEP.md: {len(data)} pairings, {n_loss} (pairing, size) points where topolab OT is not faster")


if __name__ == "__main__":
    main()
