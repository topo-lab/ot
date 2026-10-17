"""Write a post-commit report with the actual gated head, avoiding a self-hash."""
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
summary = json.loads((HERE / "summary.json").read_text())
sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
exit_code = int((HERE / "gate-exit.txt").read_text().strip())
log = (HERE / "gate.log").read_text()
assert exit_code == 0 and f"ci-local-gate: {sha} may be pushed" in log
lines = [
    "# droid-ot upstream harvest report", "",
    f"Final checked-out head SHA: `{sha}`.",
    f"Required local gate exit: **{exit_code}**. The gate ran from this worktree at that head.",
    "No push or pull request was made. Engine code is unchanged.", "",
    "| Package | Converted cases | Recorded source origins | Out-of-scope entries | Deferred entries | Known disagreements |",
    "|---|---:|---:|---:|---:|---:|",
]
for package, counts in summary.items():
    lines.append(f"| {package} | {counts['converted']} | {counts['source_origins']} | {counts['out_of_scope']} | {counts['deferred']} | {counts['disagreeing']} |")
lines += [
    "", f"Total: {sum(c['converted'] for c in summary.values())} runnable numeric cases.",
    "Found sources are enumerated in the research inventories and per-case manifest origins.",
    "Counts are distinct converted inputs and explicit manifest entries, not claims that",
    "all upstream tests, notebooks or papers have been converted.", "",
    "## Coverage and remaining work", "",
    "- POT: EMD/EMD2, 1-D transport, balanced Sinkhorn variants, KL-unbalanced transport,",
    "  ordinary/debiased fixed-support barycenters, sliced transport with recorded",
    "  projections, and symmetric square-loss entropic GW. Includes API doc examples",
    "  and synthetic example-script data. Original methods and stopping controls",
    "  remain recorded; reference runs use tighter, stated stopping controls.",
    "- SciPy: 1-D Wasserstein tests, doc examples, validation cases, assignment",
    "  matrices, rectangular/transposed inputs and negated-cost maximization.",
    "- LEMON: two exact uncapacitated-flow reductions, plus network tables and",
    "  asserted totals/statuses for excluded general-flow problems.",
    "- OTT-JAX: realized seeded univariate inputs and concrete grid primal problems.",
    "  Raw divided-cost conventions are explicitly converted to the public API's",
    "  Wasserstein powers. Gradient assertions and unsupported solvers are excluded.",
    "- No upstream code/comments or third-party external dataset is redistributed.",
    "- Deferred batch/size-limited cases, remaining tutorials/notebooks and paper",
    "  tables are not silently classified as unsupported. This harvest is not exhaustive.", "",
    "## Disagreements", "",
    "Four POT cases have complete `expected` and `ours` outputs in their JSON and",
    "individual analysis in `packages/ot-wasm/test/fixtures/upstream/pot/DISAGREEMENTS.md`.",
    "The tests explicitly pin our current output and `converged: false` in these cases.",
    "Exact-rational marginal errors and an exact Jensen lower bound reject the zero-cost",
    "underflowed Sinkhorn reference. Debiased first-order checks favor our histogram's",
    "stationarity but certify neither minimizer. The GW reference fails feasibility",
    "acceptance; neither nonconvex result is a proven global optimum.", "",
    "## Validation", "",
    "- Installed POT selected upstream tests and the unbalanced recapture exited 0.",
    "- Six synthetic POT example scripts completed. Two doctest expectations failed",
    "  and the quickstart script hit ImportError; these are recorded, not claimed as passes.",
    "- `npm test --prefix packages/ot-wasm` passed through the required test-file runner.",
    "- The required gate passed native formatting, clippy, release tests, rustdoc,",
    "  100% line coverage, wasm build/binding tests, npm install/build/test, path",
    "  checks and the wasm size budget at the final SHA above.",
    "- WebGPU parity was not requested by the gate and was not run.",
    "- An initial stale-build typecheck and premature fixture invocation failed;",
    "  regenerated build artifacts and completed manifests resolved those setup failures.", "",
    "Gate log: `droid-ot/gate.log` (local, ignored; contains build-local paths).",
    "Scripts, inventories, controls, acceptance diagnostics and reproduction notes:",
    "`droid-ot/README.md` and adjacent files.", "",
    "This report is generated after the final commit and gate so it can contain",
    "that commit's actual SHA without requiring an impossible self-referential hash.",
]
(HERE.parent / "droid-ot-report.md").write_text("\n".join(lines)+"\n")
