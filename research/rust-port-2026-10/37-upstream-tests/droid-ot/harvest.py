"""Create data fixtures and provenance, without copying upstream implementations."""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import warnings

for backend in ("PYTORCH", "JAX", "CUPY", "TENSORFLOW"):
    os.environ[f"POT_BACKEND_DISABLE_{backend}"] = "1"

import numpy as np
import ot
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import shortest_path
from scipy.stats import wasserstein_distance

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FIXTURES = ROOT / "packages/ot-wasm/test/fixtures/upstream"
REPOS = {
    "pot": ("https://github.com/PythonOT/POT", ot.__version__, "MIT"),
    "scipy": ("https://github.com/scipy/scipy", scipy.__version__, "BSD-3-Clause"),
    "lemon": ("https://github.com/tpet/lemon", "1.3.1 source mirror", "BSL-1.0"),
    "ott": ("https://github.com/ott-jax/ott", "0.6.0", "Apache-2.0"),
}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def provenance(package, path, name):
    url, version, license = REPOS[package]
    commit = subprocess.check_output(["git", "-C", str(HERE / "sources" / package), "rev-parse", "HEAD"], text=True).strip()
    return dict(source_url=f"{url}/blob/{commit}/{path}", repository_url=url,
                version=version, commit=commit, original_path=path, test_name=name, license=license)


class Corpus:
    def __init__(self, package):
        self.package = package
        self.cases = []
        self.exclusions = []

    def add(self, case, sources, obtained, tolerance, reason, **extra):
        file = f"{case['id']}.json"
        write(FIXTURES / self.package / file, case)
        self.cases.append(dict(id=case["id"], file=file, status="converted", sources=sources,
                               expected_obtained=obtained, tolerance=dict(absolute=tolerance, relative=0, reason=reason),
                               **extra))

    def exclude(self, path, name, reason, status="out of scope", **extra):
        self.exclusions.append(dict(status=status, **provenance(self.package, path, name), reason=reason, **extra))

    def finish(self):
        inventory = []
        source = HERE / "sources" / self.package
        for file in sorted(source.rglob("*")):
            if not file.is_file() or ".git" in file.parts:
                continue
            rel = str(file.relative_to(source))
            parts = set(file.relative_to(source).parts)
            if not parts.intersection({"test", "tests", "examples", "docs", "doc", "notebooks", "data", "datasets", "demo"}) and file.suffix not in (".rst", ".ipynb"):
                continue
            names = []
            if file.suffix == ".py":
                try:
                    names = [node.name for node in ast.walk(ast.parse(file.read_text()))
                             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test")]
                except (SyntaxError, UnicodeError):
                    pass
            inventory.append(dict(path=rel, test_names=names, bytes=file.stat().st_size))
        write(FIXTURES / self.package / "MANIFEST.json", dict(
            schema_version=1, package=self.package, upstream=provenance(self.package, "LICENSE", "repository license"),
            policy="Only numerical inputs, outputs, properties and source identifiers are redistributed. No upstream code or comments.",
            inventory_file=f"research/rust-port-2026-10/37-upstream-tests/droid-ot/{self.package}-inventory.json (repository-relative)",
            coverage="Inventoried repository sources; converted and excluded cases below. An inventory is discovery, not a claim that every discovered test has been converted.",
            cases=self.cases, excluded=self.exclusions))
        write(HERE / f"{self.package}-inventory.json", inventory)
        return dict(converted=len(self.cases), out_of_scope=sum(e["status"] == "out of scope" for e in self.exclusions),
                    deferred=sum(e["status"] == "not converted" for e in self.exclusions),
                    source_files=len(inventory), discovered_test_functions=sum(len(e["test_names"]) for e in inventory))


def pot():
    corpus = Corpus("pot")
    captured = json.loads((HERE / "captured_pot.json").read_text())
    for c in captured:
        p, kind = c["input"], c["kind"]
        sources = [dict(**provenance("pot", s["path"], s["test"]), call=s["call"]) for s in c.pop("sources")]
        obtained = "Recorded by rerunning installed POT on captured upstream input; tighter stopping controls target the same fixed point, not upstream iteration trajectories."
        acceptance = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if kind in ("emd", "emd_1d"):
                M = np.array(p["M"]).reshape(len(p["a"]), len(p["b"]))
                plan = ot.emd(p["a"], p["b"], M, numItermax=1000000)
                c["expected"] = dict(plan=plan.ravel().tolist(), cost=float(ot.emd2(p["a"], p["b"], M, numItermax=1000000)))
                tol = 1e-9 * max(1, abs(c["expected"]["cost"]))
            elif kind == "one_d":
                c["expected"] = dict(value=float(ot.wasserstein_1d(*[np.array(p[k]) for k in ("x", "y", "a", "b")], p=p["p"])))
                tol = 1e-10
            elif kind == "sliced":
                x = np.array(p["x"]).reshape(-1, p["d"])
                y = np.array(p["y"]).reshape(-1, p["d"])
                P = np.array(p["projections"]).reshape(-1, p["d"]).T
                c["expected"] = dict(value=float(ot.sliced_wasserstein_distance(x, y, np.array(p["a"]), np.array(p["b"]), projections=P, p=p["p"])))
                tol = 1e-10
            elif kind in ("sinkhorn", "unbalanced"):
                M = np.array(p["M"]).reshape(len(p["a"]), len(p["b"]))
                a, b = np.array(p["a"]), np.array(p["b"])
                if kind == "sinkhorn":
                    plan = ot.sinkhorn(a, b, M, p["reg"], method="sinkhorn_log", numItermax=100000, stopThr=1e-13)
                    acceptance["marginal_l1"] = float(abs(plan.sum(1)-p["a"]).sum()+abs(plan.sum(0)-p["b"]).sum())
                    tol = 1e-8
                else:
                    plan = ot.unbalanced.sinkhorn_unbalanced(a, b, M, p["reg"], float(p["regM"]),
                                                            reg_type="kl", numItermax=100000, stopThr=1e-13)
                    tol = 1e-7
                c["expected"] = dict(plan=plan.ravel().tolist(), cost=float(np.sum(plan * M)), mass=float(plan.sum()))
                acceptance["controls"] = dict(stopThr=1e-13, numItermax=100000)
            elif kind in ("barycenter", "debiased"):
                A = np.array(p["hists"]).reshape(-1, p["n"]).T
                M = np.array(p["M"]).reshape(p["n"], p["n"])
                solver = ot.bregman.barycenter_debiased if kind == "debiased" else ot.bregman.barycenter
                weights = np.array(p["weights"])
                bar = solver(A, M, p["reg"], weights, method="sinkhorn_log", numItermax=20000, stopThr=1e-12)
                bar2 = solver(A, M, p["reg"], weights, method="sinkhorn_log", numItermax=40000, stopThr=1e-12)
                acceptance = dict(doubled_budget_drift=float(np.max(abs(bar-bar2))), mass=float(bar.sum()),
                                  controls=dict(stopThr=1e-12, numItermax=20000, doubled=40000))
                c["expected"] = dict(barycenter=bar.tolist())
                tol = 1e-7
            elif kind == "gromov":
                n, m = len(p["a"]), len(p["b"])
                C1, C2 = np.array(p["C1"]).reshape(n, n), np.array(p["C2"]).reshape(m, m)
                plan = ot.gromov.entropic_gromov_wasserstein(
                    C1, C2, np.array(p["a"]), np.array(p["b"]), loss_fun="square_loss", epsilon=p["reg"],
                    G0=np.array(p["initialPlan"]).reshape(n, m), max_iter=1000, tol=1e-12,
                    numItermax=100000, stopThr=1e-13)
                objective = np.einsum("ijkl,ik,jl->", (C1[:, :, None, None]-C2[None, None, :, :])**2, plan, plan)
                c["expected"] = dict(plan=plan.ravel().tolist(), cost=float(objective))
                acceptance["marginal_l1"] = float(abs(plan.sum(1)-p["a"]).sum()+abs(plan.sum(0)-p["b"]).sum())
                tol = 1e-8
            else:
                raise ValueError(kind)
        acceptance["warnings"] = sorted(set(str(w.message) for w in caught))
        finite = all(np.isfinite(np.asarray(v)).all() for v in c["expected"].values())
        if not finite:
            # Keep the input and nonfinite-output classification, not invalid JSON.
            c["expected"] = dict(classification="nonfinite upstream output")
            c["reference_unresolved"] = True
        if acceptance.get("marginal_l1", 0) > 1e-8 or acceptance.get("doubled_budget_drift", 0) > 1e-7:
            c["reference_unresolved"] = True
        corpus.add(c, sources, obtained, tol,
                   "Existing ordinary oracle gates: EMD 1e-9 scaled, 1-D/sliced 1e-10, Sinkhorn/GW 1e-8, unbalanced/barycenters 1e-7; docs/NUMERICAL_CONTRACTS.md and test/fixtures.test.mjs.",
                   reference_acceptance=acceptance)
    # No feature or size limit is silently relabeled as an unsupported API.
    for e in json.loads((HERE / "capture_skips.json").read_text()):
        path, name = e["test"].split("::", 1)
        reason = e["reason"]
        deferred = any(s in reason for s in ("corpus size", "projections", "batched", "invalid", "malformed", "unequal"))
        corpus.exclude(path, name, reason, status="not converted" if deferred else "out of scope", call=e["call"])
    for path, name, reason in [
        ("test/test_ot.py", "test_lp_barycenter", "Unregularized LP barycenters are not entropic fixed-support barycenters."),
        ("test/test_sliced.py", "test_max_sliced_different_dists", "No maximum-sliced or spherical-sliced solver."),
        ("test/test_1d_solver.py", "test_wasserstein_1d_circle", "No circular quantile solver; ordinary EMD subproblems may still be harvested."),
        ("test/gromov/test_bregman.py", "fused, KL-loss, proximal and semirelaxed families", "Only symmetric square-loss entropic PGD GW is exposed."),
        ("test/unbalanced/test_sinkhorn.py", "unbalanced barycenters", "No unbalanced barycenter API."),
        ("ot/datasets.py", "bundled datasets", "No external dataset redistributed. Synthetic upstream fixtures are recorded as numeric arrays."),
        ("docs/source/index.rst", "papers and bibliography", "References were inventoried; no independently reconstructible published numerical table harvested.",),
    ]:
        corpus.exclude(path, name, reason, status="not converted" if "harvested" in reason else "out of scope")
    return corpus.finish()


def scipy_cases():
    corpus = Corpus("scipy")
    path = "scipy/stats/tests/test_stats.py"
    tree = ast.parse((HERE / "sources/scipy" / path).read_text())
    count = 0
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != "TestWassersteinDistance":
            continue
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            for node in ast.walk(method):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "wasserstein_distance":
                    continue
                try:
                    args = [ast.literal_eval(v) for v in node.args]
                except ValueError:
                    if method.name == "test_inf_values":
                        corpus.exclude(path, f"{cls.name}.{method.name}:L{node.lineno}",
                                       "Infinite coordinates are outside ot-wasm's finite support contract.")
                    continue
                p = dict(x=args[0], y=args[1], p=1)
                if len(args) > 2:
                    p.update(a=args[2], b=args[3])
                value = float(wasserstein_distance(*args))
                c = dict(id=f"wasserstein-{count:02d}", kind="one_d", input=p, expected=dict(value=value))
                tol = 0 if value in (0, .25, .5, 1, 10) else 1e-10
                corpus.add(c, [provenance("scipy", path, f"{cls.name}.{method.name}:L{node.lineno}")],
                           "Recorded installed SciPy 1.15.3; numeric assertions and equivalence properties in the source test.",
                           tol, "Exact dyadic/zero results; otherwise the existing 1-D oracle absolute gate 1e-10.")
                count += 1
    u = np.arange(-10, 30, .3)
    for weighted in (False, True):
        a = np.arange(len(u), dtype=float) if weighted else np.ones(len(u))
        b = a[::-1]
        p = dict(x=u.tolist(), y=np.zeros_like(u).tolist(), a=a.tolist(), b=b.tolist(), p=1)
        c = dict(id=f"collapse-{weighted}", kind="one_d", input=p,
                 expected=dict(value=float(wasserstein_distance(u, np.zeros_like(u), a, b))))
        corpus.add(c, [provenance("scipy", path, "TestWassersteinDistance.test_collapse")],
                   "Recorded installed SciPy; upstream asserts the absolute first moment.", 1e-10, "Existing 1-D oracle gate.")
    for i, args in enumerate([
        ([0, 1, 3], [5, 6, 8]),
        ([0, 1], [0, 1], [3, 1], [2, 2]),
        ([3.4, 3.9, 7.5, 7.8], [4.5, 1.4], [1.4, .9, 3.1, 7.2], [3.2, 3.5]),
    ]):
        p = dict(x=args[0], y=args[1], p=1)
        if len(args) == 4:
            p.update(a=args[2], b=args[3])
        corpus.add(dict(id=f"doc-wasserstein-{i}", kind="one_d", input=p,
                        expected=dict(value=float(wasserstein_distance(*args)))),
                   [provenance("scipy", "scipy/stats/_stats_py.py", "wasserstein_distance docstring")],
                   "Recorded installed SciPy; the documentation also prints the numerical answer.",
                   0 if i < 2 else 1e-10, "Exact dyadic results or the existing 1-D gate.")
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != "TestCdfDistanceValidation":
            continue
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            for node in ast.walk(method):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "assert_raises":
                    continue
                try:
                    args = [ast.literal_eval(v) for v in node.args[2:]]
                except ValueError:
                    corpus.exclude(path, f"{cls.name}.{method.name}", "Nonfinite weight data are not represented in JSON.")
                    continue
                try:
                    wasserstein_distance(*args)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Expected SciPy validation failure")
                p = dict(x=args[0], y=args[1])
                if len(args) >= 3:
                    p["a"] = args[2]
                if len(args) >= 4:
                    p["b"] = args[3]
                corpus.add(dict(id=f"validation-{node.lineno}", kind="one_d_error", input=p,
                                expected=dict(error="RangeError"), upstream_expected=dict(error="ValueError")),
                           [provenance("scipy", path, f"{cls.name}.{method.name}:L{node.lineno}")],
                           "Asserted and reproduced SciPy ValueError; mapped to the public JS RangeError value-validation contract.",
                           0, "Exact rejection, not text matching across languages.")
    matching = "scipy/sparse/csgraph/tests/test_matching.py"
    mtree = ast.parse((HERE / "sources/scipy" / matching).read_text())
    assignment = next(n for n in mtree.body if isinstance(n, ast.Assign) and
                      any(isinstance(t, ast.Name) and t.id == "linear_sum_assignment_test_cases" for t in n.targets))
    finite = assignment.value.args[1].elts[:4]
    matrices = [(ast.literal_eval(n.elts[0]), "linear_sum_assignment_test_cases") for n in finite]
    matrices += [
        ([[4, 1, 3], [2, 0, 5], [3, 2, 2]], "scipy.optimize.linear_sum_assignment docstring"),
        ([[1, 2, 3], [4, 5, 6]], "test_linear_sum_assignment_input_object"),
        (np.eye(3).tolist(), "test_linear_sum_assignment_input_bool"),
        (np.ones((8, 8)).tolist(), "test_constant_cost_matrix"),
    ]
    for i, (matrix, name) in enumerate(matrices):
        for transpose in (False, True):
            C = np.array(matrix, dtype=float)
            if transpose:
                C = C.T
            row, col = linear_sum_assignment(C)
            max_row, max_col = linear_sum_assignment(-C, maximize=True)
            size = max(C.shape)
            M = np.zeros((size, size))
            M[:C.shape[0], :C.shape[1]] = C
            case = dict(id=f"assignment-{i}-{int(transpose)}", kind="emd",
                        input=dict(a=[1]*size, b=[1]*size, M=M.ravel().tolist()),
                        expected=dict(cost=float(C[row, col].sum())),
                        upstream_input=dict(matrix=C.tolist(), rows=row.tolist(), columns=col.tolist()),
                        upstream_maximization=dict(matrix=(-C).tolist(), maximize=True,
                                                   rows=max_row.tolist(), columns=max_col.tolist(),
                                                   cost=float((-C)[max_row, max_col].sum())),
                        transformation="Zero-cost dummy rows/columns complete rectangular partial assignments; integer unit masses preserve the exact objective. Tied permutations need not be identical.")
            original_path = matching if i < 4 else "scipy/optimize/tests/test_linear_assignment.py"
            if i == 4:
                original_path = "scipy/optimize/_lsap.c"
            corpus.add(case, [provenance("scipy", original_path, name)],
                       "Recorded installed SciPy's assignment and integer objective, including transposes and the equivalent negated-cost maximization.", 0,
                       "Integer costs and unit masses have exact representable objectives; compare optimal value and EMD certificate, not arbitrary tied permutations.")
    corpus.exclude(matching, "linear_sum_assignment_test_cases infinity pattern",
                   "Forbidden edges represented by infinity are not finite OT costs.")
    corpus.exclude("scipy/optimize/tests/test_linear_assignment.py", "test_two_methods_give_same_result_on_many_sparse_inputs",
                   "Sparse forbidden-edge assignment uses infinity costs.")
    corpus.exclude("scipy/optimize/tests/test_linear_assignment.py", "test_linear_sum_assignment_trivial_cost",
                   "Empty assignment is not positive-mass transport.")
    corpus.exclude("scipy/optimize/tests/test_linear_assignment.py", "dtype and invalid input tests",
                   "NumPy object/string/bool matrix coercion is not the JS API's type contract.")
    return corpus.finish()


def lemon():
    corpus = Corpus("lemon")
    path = "test/min_cost_flow_test.cc"
    text = (HERE / "sources/lemon" / path).read_text()
    networks = {}
    for name in ("test_lgf", "test_neg1_lgf", "test_neg2_lgf"):
        literals = re.search(rf"char {name}\[\]\s*=\s*(.*?);", text, re.S).group(1)
        data = "".join(ast.literal_eval(s) for s in re.findall(r'"(?:[^"\\]|\\.)*"', literals))
        networks[name] = data
    # LGF is solely table data. Its numeric labels and column headings are not code.
    for name, data in networks.items():
        (FIXTURES / "lemon").mkdir(parents=True, exist_ok=True)
        (FIXTURES / "lemon" / f"{name}.lgf").write_text(data)
    data = networks["test_lgf"]
    nodes, arcs = data.split("@arcs\n")
    rows = [list(map(int, line.split())) for line in nodes.splitlines()[2:] if line.strip()]
    arc_rows = [list(map(int, line.split())) for line in arcs.split("@attributes")[0].splitlines()[1:] if line.strip()]
    graph = np.full((12, 12), np.inf)
    np.fill_diagonal(graph, 0)
    for u, v, *_ in arc_rows:
        graph[u-1, v-1] = 1
    distances = shortest_path(graph, directed=True)
    for lower_column, supply_column, expected, number in [(4, 1, 74, 5), (5, 2, 94, 6)]:
        supply = np.array([row[supply_column] for row in rows])
        offset = 0
        for arc in arc_rows:
            u, v = arc[:2]
            lower = arc[lower_column]
            supply[u-1] -= lower
            supply[v-1] += lower
            offset += lower
        positive, negative = np.flatnonzero(supply > 0), np.flatnonzero(supply < 0)
        costs = distances[np.ix_(positive, negative)]
        assert np.isfinite(costs).all()
        case = dict(id=f"uncapacitated-{number}", kind="emd",
                    input=dict(a=supply[positive].tolist(), b=(-supply[negative]).tolist(), M=costs.ravel().tolist()),
                    expected=dict(cost=expected-offset), upstream_expected=dict(total_cost=expected), offset=offset,
                    original_network="test_lgf.lgf",
                    transformation="Shift lower bounds into residual supplies and add their constant cost; replace uncapacitated unit-cost paths by shortest-path ground costs. Every transport plan lifts to a flow and every flow decomposes into paths plus nonnegative cycles.")
        corpus.add(case, [provenance("lemon", path, f"runMcfTest basic test -{number}")],
                   "Integer total cost asserted by upstream; exact uncapacitated transshipment-to-transport reduction.", 0,
                   "All masses, path lengths, lower-bound offset and optimum are exactly representable integers.")
    expected_totals = {1: 5240, 2: 7620, 3: 5970, 4: 8010, 7: 0, 9: 6360,
                       10: 3530, 11: 4540, 14: -40000, 16: -300, 18: -300,
                       19: 5080, 20: 5930}
    for number in list(range(1, 5)) + list(range(7, 22)):
        expected = dict(status="OPTIMAL", cost=expected_totals[number]) if number in expected_totals else dict(
            status="INFEASIBLE" if number in (8, 12, 21) else "UNBOUNDED")
        corpus.exclude(path, f"runMcfTest -{number}",
                       "General graph capacities, infeasibility/unboundedness, zero mass, or GEQ/LEQ supplies have no balanced complete-bipartite OT counterpart.",
                       network_files=["test_lgf.lgf", "test_neg1_lgf.lgf", "test_neg2_lgf.lgf"],
                       expected=expected, expected_obtained="Asserted by the pinned upstream test; -16/-17 select different algorithm support branches.")
    corpus.exclude(path, "empty graph", "OT requires positive mass.")
    corpus.exclude("doc/min_cost_flow.dox", "GEQ/LEQ definitions", "General constrained flow, no concrete numerical example in this document.")
    return corpus.finish()


if __name__ == "__main__":
    summaries = dict(pot=pot(), scipy=scipy_cases(), lemon=lemon())
    write(HERE / "summary.json", summaries)
    print(summaries)
