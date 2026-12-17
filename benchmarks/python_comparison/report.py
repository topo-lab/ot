#!/usr/bin/env python3
"""Write RESULTS.md from out/: pooled timings of all rounds, the checks, and the calibration.

    python report.py            # writes RESULTS.md next to this script
"""
import datetime
import json

import numpy as np

import calibrate
import common as cm

MAN = cm.manifest()
CASES = {c["id"]: c for c in MAN["cases"]}


def read_timings():
    times, checks, last, rounds, loads = {}, {}, {}, set(), []
    for line in (cm.OUT / "timings.jsonl").read_text().splitlines():
        r = json.loads(line)
        key = (r["side"], r["case"], r["label"])
        times.setdefault(key, []).extend(r["times_ms"])
        if "check" in r:
            checks[key] = r["check"]
        last[key] = r
        rounds.add(r["round"])
        if r.get("load"):
            loads.append(r["load"][0])
    return times, checks, last, sorted(rounds), loads


TIMES, CHECKS, LAST, ROUNDS, LOADS = read_timings()


def ours_side(case):
    return "gpu-js" if case.get("gpu") else "js"


def py_side(label):
    return "py-mps" if "MPS" in label else "py"


def ms(v):
    if v >= 100:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def e(v):
    return "n/a" if v is None else f"{v:.1e}"


# ------------------------------------------------------------------ topolab OT results, measured once
_ours = {}


def ours(case, label):
    key = (case["id"], label)
    if key not in _ours:
        _ours[key] = cm.read_js(case["id"], label, "gpu" if case.get("gpu") else "js")
    return _ours[key]


_stats = {}


def ours_stats(case):
    """float64 measures of the topolab OT result the table pairs with Python (round-1 save)."""
    if case["id"] in _stats:
        return _stats[case["id"]]
    fn, n = case["fn"], case.get("n")
    out = {}
    if fn == "sinkhorn":
        r = ours(case, "sinkhorn")
        a, C = cm.uniform(n), cm.load(f"C_{n}")
        out = cm.plan_stats(cm.plan_from_potentials(a, a, C, r["f"], r["g"], case["reg"]), a, a, C)
        out["iterations"] = r["iterations"]
    elif fn == "sinkhornUnbalanced":
        r, ref = ours(case, "sinkhornUnbalanced"), cm.read_cal("js", case["id"])["ref"]
        a, C = cm.uniform(n), cm.load(f"C_{n}")
        P = cm.plan_from_potentials(a, a, C, r["f"], r["g"], case["reg"])
        out = cm.plan_stats(P, a, a, C)
        out["plan_l1_ref"] = cm.l1(P, cm.plan_from_potentials(a, a, C, ref["f"], ref["g"], case["reg"]))
    elif fn == "barycenter":
        r, ref = ours(case, "barycenter"), cm.read_cal("js", case["id"])["ref"]
        out = {"p": np.asarray(r["p"], float), "bary_l1_ref": cm.l1(r["p"], ref["p"])}
    elif fn == "entropicGromovWasserstein":
        r, ref = ours(case, "entropicGromovWasserstein"), cm.read_cal("js", case["id"])["ref"]
        T = np.asarray(r["plan"], float).reshape(n, n)
        out = {"gw_loss": cm.gw_loss(T, cm.load(f"gw_d1_{n}"), cm.load(f"gw_d2_{n}")), "plan_l1_ref": cm.l1(T, np.asarray(ref["plan"], float).reshape(n, n)),
               "gwDiscrepancy": r["gwDiscrepancy"], "iterations": r["iterations"]}
    elif fn == "sinkhornDivergence":
        ref = cm.read_cal("js", case["id"])["ref"]
        out = {lab: cm.rel(ours(case, lab)["divergence"], ref["divergence"]) for lab in case["ours"]}
    elif fn == "GpuSinkhorn.solve":
        r = ours(case, "GpuSinkhorn.solve")
        out = calibrate.gpu_stats(case, r)
        out["cost_rel_ref"] = cm.rel(out["cost"], cm.read_cal("js", case["id"])["ref"]["transportCost"])
        out["iterations"] = r["iterations"]
    elif fn == "GpuMatmul.multiply":
        A, B = cm.load(f"mm_a_{n}"), cm.load(f"mm_b_{n}")
        exact = A @ B
        Cg = ours(case, "GpuMatmul.multiply")["C"].astype(np.float64).reshape(n, n)
        out = {"rel_err": float(np.abs(Cg - exact).max() / np.abs(exact).max())}
    _stats[case["id"]] = out
    return out


def agreement(case, our_label, py_label):
    fn = case["fn"]
    if py_label is None:
        if fn == "emdVerify":
            v = ours(case, our_label)["verdict"]
            return "no counterpart; certificate holds" if v == "" else f"certificate fails: {v}"
        return "n/a"
    pc = CHECKS.get((py_side(py_label), case["id"], py_label), {})
    if fn == "initOt":
        return "n/a: load time; `import ot` also loads torch (POT imports every installed backend) and scikit-learn"
    if fn == "pairwiseCost":
        return f"max abs diff / max = {e(pc['max_abs_diff_vs_ours'] / pc['max_abs'])}"
    if fn == "sinkhorn":
        s = ours_stats(case)
        return f"cost rel. diff {e(cm.rel(s['cost'], pc['cost']))}; L1 marginal error: topolab OT {e(s['marg_l1'])}, POT {e(pc['marg_l1'])}"
    if fn == "sinkhornPlan":
        return f"max abs diff / max = {e(pc['max_abs_diff_vs_ours'] / pc['max_abs'])}"
    if fn == "sinkhornDivergence":
        o = ours(case, our_label)["divergence"]
        return (f"rel. diff {e(cm.rel(o, pc['divergence']))}; vs reference: topolab OT {e(ours_stats(case)[our_label])}, "
                f"POT {e(pc['div_rel'])}")
    if fn == "emd":
        return f"cost rel. diff {e(cm.rel(ours(case, our_label)['cost'], pc['cost']))}"
    if fn in ("wasserstein1d", "slicedWasserstein"):
        return f"rel. diff {e(cm.rel(ours(case, our_label)['value'], pc['value']))}"
    if fn == "randomDirections":
        return (f"different generators (values not comparable); max abs(norm − 1): topolab OT {e(ours(case, our_label)['maxNormErr'])}, "
                f"POT {e(pc['max_norm_err'])}")
    if fn == "sinkhornUnbalanced":
        s = ours_stats(case)
        return (f"cost rel. diff {e(cm.rel(s['cost'], pc['cost']))}, mass {e(cm.rel(s['mass'], pc['mass']))}; "
                f"plan L1 vs reference: topolab OT {e(s['plan_l1_ref'])}, POT {e(pc['plan_l1_ref'])}")
    if fn == "barycenter":
        s = ours_stats(case)
        return f"L1 diff {e(cm.l1(s['p'], pc['p']))}; L1 vs reference: topolab OT {e(s['bary_l1_ref'])}, POT {e(pc['bary_l1_ref'])}"
    if fn == "entropicGromovWasserstein":
        s = ours_stats(case)
        return (f"GW loss rel. diff {e(cm.rel(s['gw_loss'], pc['gw_loss']))}; plan L1 vs reference: topolab OT {e(s['plan_l1_ref'])}, "
                f"POT {e(pc['plan_l1_ref'])}")
    if fn in ("diagramWasserstein", "diagramBottleneck"):
        o, p = ours(case, our_label)["value"], pc["value"]
        if py_label == "persim.wasserstein":
            return (f"different quantity: {p:.6g} vs topolab OT {o:.6g} (persim charges the diagonal at the Euclidean distance "
                    f"(d−b)/√2, topolab OT and GUDHI at the L∞ distance (d−b)/2)")
        return f"rel. diff {e(cm.rel(o, p))}"
    if fn == "GpuSinkhorn.solve":
        s = ours_stats(case)
        return (f"L1 marginal error: topolab OT {e(s['marg_l1'])}, POT {e(pc['marg_l1'])}; cost vs float64 reference: "
                f"topolab OT {e(s['cost_rel_ref'])}, POT {e(pc['cost_rel_ref'])}")
    if fn == "GpuMatmul.multiply":
        return f"max error / max vs float64 product: topolab OT {e(ours_stats(case)['rel_err'])}, {py_label.split(' ')[0]} {e(pc['rel_err'])}"
    return "?"


def row(case, our_label, py_label):
    ot = TIMES.get((ours_side(case), case["id"], our_label))
    o = f"{ms(min(ot))} / {ms(float(np.median(ot)))}" if ot else "not run"
    if py_label is None:
        return [our_label, "none", case["size"], o, "—", "—", agreement(case, our_label, None)], None
    pt = TIMES.get((py_side(py_label), case["id"], py_label))
    p = f"{ms(min(pt))} / {ms(float(np.median(pt)))}" if pt else "not run"
    ratio = min(pt) / min(ot) if ot and pt else None
    rs = "—" if ratio is None else (f"{ratio:.3g}" if ratio < 100 else f"{ratio:,.0f}")
    try:
        ag = agreement(case, our_label, py_label)
    except (KeyError, TypeError) as ex:
        ag = f"check missing ({ex})"
    if CHECKS.get((py_side(py_label), case["id"], py_label), {}).get("capped"):
        ag += " (Python side stopped at its iteration cap)"
    saved = ours(case, case["ours"][0]) if case["fn"] != "initOt" else None
    if saved is not None and saved.get("converged") is False:
        ag += " (topolab OT stopped at its iteration cap)"
    return [our_label, py_label, case["size"], o, p, rs, ag], ratio


RULES = {
    "sinkhorn": ("`tol` on ‖P1−a‖₁ + ‖Pᵀ1−b‖₁, checked every sweep; ε-scaling 0.5; maxIter 1e5",
                 "`stopThr` (\"stop threshold on error\", POT's own error); numItermax 1e5"),
    "sinkhornDivergence": ("`tol` as for `sinkhorn`, applied to each of the three solves",
                           "`stopThr` passed to each solve (3× sinkhorn2) or to empirical_sinkhorn_divergence; 1e5 iterations"),
    "sinkhornUnbalanced": ("`tol` on the fixed-point residual max|f_new − f| ≤ tol·ε; ε-scaling 0.5; maxIter 1e5",
                           "`stopThr` (\"stop threshold on error\"); numItermax 1e5"),
    "barycenter": ("`tol` on ‖p_new − p‖₁; maxIter 1e5", "`stopThr` (\"stop threshold on error\"); numItermax 1e5"),
    "entropicGromovWasserstein": ("`tol` on ‖P_new − P‖_F between outer steps (inner Sinkhorn tol 1e-12, warm-started); maxIter 1e5",
                          "`tol` (\"stop threshold on error\"); max_iter 1e5; inner ot.sinkhorn at its defaults"),
    "GpuSinkhorn.solve": ("`tol` on ‖P1−a‖₁ evaluated in f32 every 10 sweeps; ε-scaling 0.5; maxIter 2e4",
                          "`stopThr` (\"stop threshold on error\"), computed by POT in float32 on MPS; numItermax 2e4"),
}
MEASURES = {"marg_l1": "‖P1−a‖₁ + ‖Pᵀ1−b‖₁", "div_rel": "|S − S_ref| / S_ref", "plan_l1_ref": "‖P − P_ref‖₁",
            "bary_l1_ref": "‖p − p_ref‖₁"}


def cell(s):
    """Markdown table cell: escape the pipes of |x| notation."""
    return str(s).replace("|", "\\|")


def accuracy_table():
    cal = json.loads((cm.OUT / "calibration.json").read_text())
    lines = ["| case | side | stopping rule | chosen value | final error | target |", "|---|---|---|---|---|---|"]
    for t in cal:
        case = CASES[t["case"]]
        side = "topolab OT" if t["side"] == "ot-wasm" else t["label"]
        rule = RULES[case["fn"]][0 if t["side"] == "ot-wasm" else 1]
        met = "" if t["met"] else " (not met)"
        cells = [f"{case['fn']} {case['size']}", side, rule, f"{t['choice']:.0e}", f"{e(t['error_at_choice'])}{met}",
                 f"{MEASURES[t['measure']]} ≤ {t['target']:.0e}"]
        lines.append("| " + " | ".join(cell(c) for c in cells) + " |")
    return "\n".join(lines), cal


def crosscheck(cal):
    """How close POT gets to the topolab OT references at its tightest grid value (largest over cases and methods)."""
    names = {"sinkhornDivergence": "divergence, relative", "sinkhornUnbalanced": "unbalanced plan, L1",
             "barycenter": "barycenter, L1", "entropicGromovWasserstein": "GW plan, L1"}
    worst = {}
    for t in cal:
        fn = CASES[t["case"]]["fn"]
        if t["side"] != "ot-wasm" and fn in names and t["errors"][-1] is not None:
            worst[fn] = max(worst.get(fn, 0.0), t["errors"][-1])
    if not worst:
        return ""
    parts = [f"{v:.1e} ({names[k]})" for k, v in worst.items()]
    return ("POT, run at its tightest grid value, lands within " + ", ".join(parts[:-1]) + " and " + parts[-1] +
            " of these references, so both sides converge to the same solutions.")


SLOWER_NOTES = {
    "barycenter": ("plain IBP runs on stabilised kernels with over-relaxed steps; POT's "
                   "`method='sinkhorn'` multiplies by the kernel through OpenBLAS."),
    "randomDirections": ("xoshiro128** in TypeScript; d = 3 uses Marsaglia's disc-to-sphere map, d ≥ 4 polar-method "
                         "normals, against NumPy's C generator in one vectorised call."),
    "GpuMatmul.multiply": ("the 64×64-tile f32 WGSL kernel against Apple's MPS matrix multiply through torch: about "
                           "1.2 against 0.35 ms on device-resident buffers at 1024³, and the upload and readback "
                           "through Chrome's GPU process cost about 1.8 ms there against torch's 0.55 ms."),
    "sinkhornPlan": "both sides are dominated by one exp per entry.",
    "pairwiseCost": "SciPy's compiled `cdist` loop against topolab OT's vectorised rows.",
    "sinkhornUnbalanced": ("the counterpart in these rows is POT's unstabilised `method='sinkhorn'`; the "
                           "`sinkhorn_stabilized` rows above compare with POT's stabilised variant."),
    "entropicGromovWasserstein": ("each outer step multiplies n×n matrices twice; wasm SIMD has no f64 FMA, so topolab OT's "
                          "products run at 24.6 GFLOP/s in f64 and 44 in f32 (the early steps) against about "
                          "45 for NumPy's single-threaded OpenBLAS."),
}


def slower(ratios):
    rows = sorted((r for r in ratios if r[0] < 1), key=lambda r: r[0])
    if not rows:
        return "Nowhere in this run."
    lines = []
    for ratio, _, our_label, py_label, size in rows:
        lines.append(f"- `{our_label}` vs `{py_label}` ({size}): ratio {ratio:.2g}")
    notes = sorted({fn for _, fn, _, _, _ in rows if fn in SLOWER_NOTES})
    if notes:
        lines.append("")
        lines += [f"`{fn}`: {SLOWER_NOTES[fn]}" + "\n" for fn in notes]
    return "\n".join(lines)


def before_after():
    """topolab OT before and after, from `baseline.json` (the previous run's minima and medians)."""
    path = cm.HERE / "baseline.json"
    if not path.exists():
        return ""
    base = json.loads(path.read_text())
    lines = [f"Previous run: {base['source']}. Speed-up = previous minimum ÷ this minimum.", "",
             "| function | sizes | before min / median (ms) | after min / median (ms) | speed-up |", "|---|---|---|---|---|"]
    for case in MAN["cases"]:
        for label in case["ours"]:
            b = base["ours_ms"].get(case["id"], {}).get(label)
            t = TIMES.get((ours_side(case), case["id"], label))
            if not b or not t:
                continue
            note = " ¹" if case["fn"] == "GpuMatmul.multiply" else ""
            lines.append(f"| {cell(label)}{note} | {cell(case['size'])} | {ms(b[0])} / {ms(b[1])} | {ms(min(t))} / "
                         f"{ms(float(np.median(t)))} | {b[0] / min(t):.3g} |")
    lines += ["", "¹ The previous run passed float64 arrays, converted inside the call; this one passes float32 arrays.", "",
              "The previous run had more load from other jobs (see its source line above): functions this pass left "
              "unchanged (`wasserstein1d`, `slicedWasserstein`, `diagramBottleneck`, `GpuSinkhorn.solve`, `emdVerify`, "
              "`initOt`) moved by 0.94–1.19×, which is the noise band of this comparison. `emd` and "
              "`diagramWasserstein` gained the exact final pricing phase (an extra pass over the arcs)."]
    return "\n".join(lines)


def env_lines():
    def first(side):
        return next((r for (s, _, _), r in LAST.items() if s == side), None)
    out = []
    js, gp, py, mps = first("js"), first("gpu-js"), first("py"), first("py-mps")
    if js:
        out.append(f"- topolab OT {js['env']['otWasm']} (this branch, release wasm), Node {js['env']['node']} (V8 {js['env']['v8']}), single thread")
    if gp:
        out.append(f"- GPU: headless Chrome ({gp['env']['userAgent'].split('HeadlessChrome/')[1].split(' ')[0]}), WebGPU adapter "
                   f"\"{gp['env']['gpu']}\", WGSL f32")
    if py:
        v = py["env"]
        out.append(f"- Python {v['python']}: NumPy {v['numpy']}, SciPy {v['scipy']}, POT {v['pot']}, GUDHI {v['gudhi']} (Hera via gudhi.hera), "
                   f"persim {v['persim']}; OMP/OpenBLAS/MKL/vecLib/NumExpr threads = {v['threads']}")
    if mps:
        out.append(f"- torch {mps['env']['torch']} with the MPS backend (float32; MPS has no float64)")
    if LOADS:
        out.append(f"- 1-minute load average when each result was recorded: {min(LOADS):.0f} to {max(LOADS):.0f}, median "
                   f"{float(np.median(LOADS)):.0f}, on 24 cores: other jobs were running, so minima are the reliable statistic")
    return "\n".join(out)


def main():
    rows, ratios = [], []
    for case in MAN["cases"]:
        for our_label, py_label in case["rows"]:
            r, ratio = row(case, our_label, py_label)
            rows.append(r)
            if ratio is not None and case["fn"] != "initOt":
                ratios.append((ratio, case["fn"], our_label, py_label, case["size"]))
    head = ["function", "Python counterpart", "sizes", "ours min / median (ms)", "Python min / median (ms)", "ratio", "agreement"]
    table = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    acc, cal = accuracy_table()
    rounds = ROUNDS
    dist = [(c, TIMES.get(("py-mps", c["id"], "ot.dist(sqeuclidean) torch MPS f32"))) for c in MAN["cases"] if c["fn"] == "GpuSinkhorn.solve"]
    dist_txt = "; ".join(f"n={c['n']}: {ms(min(t))} / {ms(float(np.median(t)))} ms" for c, t in dist if t)
    faster = sum(1 for r in ratios if r[0] > 1)
    md = f"""# topolab OT vs Python libraries

> **Status.** An in-repo measurement, made before the pipeline benchmark's rule of comparing with the fastest
> measured configuration of every other package, and not independently reviewed. It is history, not a current
> claim: the reviewed results are the pipeline benchmark report's Stage S and Stage M, summarised in the README
> (Speed). The ratios below compare with the competitor's settings of the day, which were not always its fastest.

Every exported function of `packages/ot-wasm` against its Python counterparts, on the same inputs
with the same parameters. Generated by `report.py` on {datetime.date.today().isoformat()} from
{len(rounds)} alternating rounds (topolab OT CPU, topolab OT GPU, Python CPU, Python MPS in each round).

**ratio** = Python minimum ÷ topolab OT minimum: above 1, topolab OT is faster. Times are milliseconds,
minimum and median over the timed calls of all rounds pooled; the ratio uses minima because other
jobs loaded the machine (see below). topolab OT is faster in {faster} of the {len(ratios)} timed pairings;
the others are listed under "Where topolab OT is slower".

## Machine and versions

- Apple M2 Ultra, macOS; CPU timings single-threaded on both sides
{env_lines()}

## Results

{chr(10).join(table)}

## Protocol

- **Inputs.** `gen.py` writes every input once (float64, seed 20261005); both runners read the same files
  and the same parameters from `data/manifest.json`. Uniform weights unless stated.
- **What is timed.** Only the library call that returns its native result: topolab OT through the public
  TypeScript API (`dist/src/index.js`, wasm built by `scripts/build_wasm.sh`); Python through the listed function.
  Plans, costs, divergences and every other summary are computed after the timer, in float64, by
  `common.py`. POT's `ot.sinkhorn` returns the plan; `sinkhorn` returns potentials and the transport
  cost, so its row pairs topolab OT's solve (and `sinkhorn + sinkhornPlan`, which also builds the plan) with
  the same POT call.
- **Calls.** One untimed call first (its result is the one checked), then untimed calls until 50 ms have
  passed (V8 compiles wasm and JS in tiers; a short call is fully optimised only after thousands of calls),
  then timed samples: 30 when a sample
  takes under 33 ms, down to 3 at 0.33 s, 2 above 1 s, 1 above 5 s, in each round. A call under 1 ms is timed
  in batches of k calls (k times the fastest of three single calls ≥ 1 ms) and a sample is the batch time ÷ k,
  on both sides alike; each GPU call completes before the next (topolab OT awaits it, torch synchronizes).
- **Threads.** Python sets OMP/OpenBLAS/MKL/vecLib/NumExpr to one thread before NumPy loads and
  `torch.set_num_threads(1)`; topolab OT runs on Node's main thread (the wasm has no threads).
- **Rounds.** `run.sh` alternates topolab OT CPU, topolab OT GPU, Python CPU and Python MPS `ROUNDS` times
  (this file: {len(rounds)} rounds).
- **Matched accuracy** (iterative solvers). Each side's stopping parameter is the loosest value on a
  1–3 grid whose returned solution meets the same target, measured in float64 from what the library
  returned (`calibrate.py`); the table below gives the rule, the chosen value and the final error on each
  side. References for the `*_ref` measures are topolab OT float64 solutions at tolerance
  {', '.join(f'{k} {v:.0e}' for k, v in MAN['protocol']['reference_tol'].items())}. {crosscheck(cal)}
- **GPU precision.** Both GPU sides are float32: topolab OT's WGSL kernels (f32 storage and arithmetic,
  WebGPU on Metal through Chrome) and POT's torch backend on MPS (float32 tensors; MPS has no float64).
  The target is an L1 marginal error of 1e-4 for both, measured in float64: POT's returned plan is widened
  to float64; topolab OT's float32 potentials define the plan a·b·exp((f+g−C)/ε), evaluated in float64 on the
  float32-rounded points the GPU used. The agreement column also compares each transport cost with a
  float64 CPU solve (topolab OT, tol 1e-10). POT's Sinkhorn is timed on a prebuilt float32 cost matrix on the GPU; building it with
  `ot.dist` on MPS takes {dist_txt or 'n/a'} (min / median) and is not in the POT column. topolab OT's
  `GpuSinkhorn.solve` takes the points, computes the cost on the fly, and its time includes the upload
  of the inputs and the readback of f, g and the cost. `GpuMatmul.multiply` takes float32 host arrays
  (converted outside the timer, as for the torch rows) and returns one; the two torch rows show the GPU
  product on resident tensors and with the transfers.

## Matched accuracy

{acc}

## Where topolab OT is slower

{slower(ratios)}

## topolab OT before and after this pass

{before_after()}

## Disagreements and gaps

- **persim.wasserstein** computes a different quantity from GUDHI and topolab OT: it matches off-diagonal
  points at L∞ distance but charges a point's distance to the diagonal as (d−b)/√2 (Euclidean), not
  (d−b)/2 (L∞). The time comparison stands; the values differ by design (checked on single-point diagrams:
  persim 0.7071 vs GUDHI 0.5 for (0, 1) against the empty diagram).
- **randomDirections** and `ot.sliced.get_random_projections` use different generators, so only the
  unit-norm property is compared.
- **Hera** (`gudhi.hera`) is an approximation with relative error ≤ δ; it is shown at its default δ = 0.01 and
  at δ = 1e-6. GUDHI's bottleneck distance with the default `e` is approximate by design; `e=0` is exact.
- **emdVerify** has no counterpart: neither POT nor SciPy exposes an LP optimality-certificate check.
- **geomloss** is not installed in the Python environment used here, so it is not compared; no package
  was installed for this comparison.
- **initOt** is compared with `import ot` in a fresh process (time to load and initialise each library);
  **version** returns a string and has no counterpart; `GpuSinkhorn.create` and `GpuMatmul.create`
  (adapter and pipeline setup) are outside every timer.

## Reproduce

```sh
# from the repository root
scripts/build_wasm.sh && (cd packages/ot-wasm && npm ci && npm run build:ts)
cd benchmarks/python_comparison
PY=/path/to/python ROUNDS=5 ./run.sh   # gen → calibrate → rounds → report
```

`run.sh` needs Python with NumPy, SciPy, POT, GUDHI and persim (torch with MPS for the GPU rows;
`NO_GPU=1` skips both GPU sides), Node (run here with v24), and Chrome with WebGPU (`CHROME`
overrides the path). Inputs and outputs go to `data/` and `out/` (git-ignored); this file is
regenerated by `report.py`.
"""
    (cm.HERE / "RESULTS.md").write_text(md)
    print(f"wrote RESULTS.md: {len(rows)} rows")


if __name__ == "__main__":
    main()
