"""Normalize metadata and pin only the four individually analysed failures."""
from fractions import Fraction
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = ROOT / "packages/ot-wasm/test/fixtures/upstream"
ALLOWED = {
    "sinkhorn-ff7b6eff7ad15241",
    "debiased-e71a6affb9a4abc7",
    "debiased-ae7ce272e624a095",
    "gromov-001efb8b452e71c1",
}
diagnostics = json.loads((HERE / "diagnostics.json").read_text())
differences = json.loads((HERE / "comparison.json").read_text())
assert {d["id"] for d in differences} == ALLOWED, "Unexpected disagreements require individual analysis"
differences = {d["id"]: d for d in differences}
summary = {}

for package in ("pot", "scipy", "lemon", "ott"):
    directory = BASE / package
    manifest = json.loads((directory / "MANIFEST.json").read_text())
    manifest["upstream"]["original_path"] = "LICENSE.txt" if package == "scipy" else "LICENSE"
    prefix = manifest["upstream"]["source_url"].rsplit("/", 1)[0]
    manifest["upstream"]["source_url"] = prefix + "/" + manifest["upstream"]["original_path"]
    manifest["inventory_file"] = f"research/rust-port-2026-10/37-upstream-tests/droid-ot/{package}-inventory.json"
    manifest["inventory_path_base"] = "repository root"
    if package == "lemon":
        manifest["upstream"]["version"] = "git source mirror"
        for entry in manifest["cases"]:
            for source in entry["sources"]:
                source["version"] = "git source mirror"
        for entry in manifest["excluded"]:
            entry["version"] = "git source mirror"
    lines = [f"# {package}: disagreements", "",
             "Engine code is unchanged. Inputs and both complete outputs are in the linked JSON.",
             "Tests pin `ours` only for the named cases, at the original comparison tolerance,",
             "and check the recorded convergence status exactly.", ""]
    count = 0
    for entry in manifest["cases"]:
        file = directory / entry["file"]
        case = json.loads(file.read_text())
        if case["kind"] in ("emd", "emd_1d"):
            p = case["input"]
            masses_dyadic = all(v in (0, .5, 1) or float(v).is_integer() for v in p["a"]+p["b"])
            integer_costs = all(float(v).is_integer() and abs(v) <= 2**30 for v in p["M"])
            if masses_dyadic and integer_costs and abs(case["expected"]["cost"]) < 2**50:
                entry["tolerance"] = dict(absolute=0, relative=0, reason="Integer or half-integer flows and bounded integer costs have exactly representable objectives.")
        if case["id"] in differences:
            count += 1
            id = case["id"]
            case["known_disagreement"] = f"DISAGREEMENTS.md#{id}"
            case["ours"] = differences[id]["ours"]
            case["analysis"] = diagnostics[id]
            entry["known_disagreement"] = case["known_disagreement"]
            lines += [f"## {id}", "", f"Input, upstream `expected`, current `ours`, and diagnostics: [{entry['file']}]({entry['file']}).", ""]
            d = diagnostics[id]
            if case["kind"] == "sinkhorn":
                p = case["input"]
                n, m = len(p["a"]), len(p["b"])
                assert all(p["M"][i*m+j] == (i-j)**2 for i in range(n) for j in range(m))
                a, b = [Fraction(v) for v in p["a"]], [Fraction(v) for v in p["b"]]
                mean_a = sum(i*v for i, v in enumerate(a))/sum(a)
                mean_b = sum(i*v for i, v in enumerate(b))/sum(b)
                bound = (mean_a-mean_b)**2
                case["analysis"]["exact_normalized_cost_lower_bound"] = f"{bound.numerator}/{bound.denominator}"
                lines += [
                    f"100-bin Gaussians, squared index distance, regularization {p['reg']}.",
                    f"POT cost {case['expected']['cost']}; ours {case['ours']['cost']}.",
                    f"Exact-rational two-marginal L1 errors: POT {d['upstream']['total_l1']:.12g}, ours {d['ours']['total_l1']:.12g}.",
                    "",
                    f"Jensen's inequality gives a normalized feasible cost at least {float(bound):.12g}:",
                    "the square of the difference of the two means. The exact rational bound is",
                    "recorded in the JSON. POT's zero cost fails this bound and is not a feasible",
                    "solution. Its underflowed plan stays on the diagonal and cannot move the",
                    "unequal Gaussian marginals. Our plan is much nearer feasibility but still",
                    "has a residual above 0.02 and reports `converged: false`. Neither output",
                    "is an accepted solution at the requested tolerance. No optimum is claimed.",
                    "The upstream reference remains explicitly unresolved.", ""]
            elif case["kind"] == "debiased":
                difference = max(abs(a-b) for a, b in zip(case["expected"]["barycenter"], case["ours"]["barycenter"]))
                lines += [
                    f"100-bin fixed-support debiased barycenter, regularization {case['input']['reg']}.",
                    f"Maximum histogram difference: {difference:.12g}, beyond 1e-7.",
                    "Both complete histograms are in the JSON. Our 100,000-step solve reports",
                    "`converged: false`. POT stops before its 20,000-step budget; repeating with",
                    "a 40,000-step maximum returns the same histogram, but this only tests its",
                    "stopping rule, not independent optimality.",
                    "",
                    "An independent first-order check solves each histogram-to-candidate OT",
                    "problem and the candidate self-OT problem to 1e-13, then evaluates",
                    "the weighted target potentials minus half the two self potentials.",
                    "For a positive constrained optimum this gradient must be constant.",
                    f"POT gradient span: {d['upstream']['gradient_span']:.12g}; ours: {d['ours']['gradient_span']:.12g}.",
                    f"Weighted gradient RMS: POT {d['upstream']['gradient_weighted_rms']:.12g}; ours {d['ours']['gradient_weighted_rms']:.12g}.",
                    f"Largest inner marginal error: {max(d['upstream']['inner_marginal_l1'], d['ours']['inner_marginal_l1']):.12g}.",
                    "The current histogram is closer to this necessary stationary condition;",
                    "neither is certified as the mathematical minimizer. The flat debiased",
                    "objective makes histogram accuracy much harder than these residuals suggest.",
                    "It would be incorrect to declare POT's histogram ground truth or mark our",
                    "exhausted result converged. This experimental disagreement remains unresolved.", ""]
            else:
                maxdiff = max(abs(a-b) for a, b in zip(case["expected"]["plan"], case["ours"]["plan"]))
                lines += [
                    "10-point symmetric square-loss entropic GW, product initial plan,",
                    f"regularization {case['input']['reg']}.",
                    f"POT quadratic objective {case['expected']['cost']}; ours {case['ours']['cost']}.",
                    f"Maximum plan difference {maxdiff:.12g}.",
                    f"Exact-rational marginal L1 error: POT {d['upstream']['total_l1']:.12g}; ours {d['ours']['total_l1']:.12g}.",
                    "POT's inner solve warns and fails the 1e-8 reference acceptance threshold.",
                    "Our plan is more feasible at this budget, but the stricter requested",
                    "inner/outer certification is not met and `converged` is false.",
                    "GW is nonconvex; neither this local plan nor POT's is certified globally",
                    "optimal. This is an unresolved reference/convergence case, not evidence",
                    "that the mathematical definitions differ.", ""]
        file.write_text(json.dumps(case, separators=(",", ":"), allow_nan=False)+"\n")
    if count == 0:
        lines += ["No disagreements at the stated tolerances in this finite corpus.", ""]
    (directory / "DISAGREEMENTS.md").write_text("\n".join(lines))
    (directory / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    summary[package] = dict(converted=len(manifest["cases"]), disagreeing=count,
                            out_of_scope=sum(e["status"] == "out of scope" for e in manifest["excluded"]),
                            deferred=sum(e["status"] == "not converted" for e in manifest["excluded"]),
                            source_origins=sum(len(e["sources"]) for e in manifest["cases"]))
(HERE / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
print(summary)
