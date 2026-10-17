"""Observe pinned OTT tests, then record their numerical transport problems."""
import importlib.util
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from ott.geometry import costs, geometry, grid, pointcloud
from ott.problems.linear import linear_problem
from ott.solvers import linear
from ott.solvers.linear import univariate

from harvest import Corpus, HERE, write

jax.config.update("jax_enable_x64", True)
corpus = Corpus("ott")
SOURCE = HERE / "sources/ott"


def module(path):
    spec = importlib.util.spec_from_file_location("upstream_" + Path(path).stem, SOURCE / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def observe(fn, *args, **kwargs):
    captured = {}

    def profile(frame, event, arg):
        if event == "return" and frame.f_code is fn.__code__:
            captured.update(frame.f_locals)

    sys.setprofile(profile)
    try:
        fn(*args, **kwargs)
    finally:
        sys.setprofile(None)
    return captured


def record_1d(x, y, a, b, exponent, path, name, cost_fn, scale=1):
    from harvest import provenance
    geom = pointcloud.PointCloud(x, y, cost_fn=cost_fn)
    prob = linear_problem.LinearProblem(geom, a=a, b=b)
    result = univariate.quantile_solver(prob, return_transport=True)
    for dimension, value in enumerate(np.asarray(result.ot_costs)):
        case = dict(id=f"quantile-{len(corpus.cases):02d}", kind="one_d",
                    input=dict(x=np.asarray(x[:, dimension]).tolist(), y=np.asarray(y[:, dimension]).tolist(),
                               a=np.asarray(prob.a).tolist(), b=np.asarray(prob.b).tolist(), p=exponent),
                    expected=dict(value=float(value)*scale),
                    upstream_output=dict(value=float(value), plan=np.asarray(result.transport_matrices.todense()[dimension]).ravel().tolist()),
                    transformation=f"Multiply upstream cost by {scale}: ot-wasm returns W_p^p; OTT SqPNorm uses one half of the squared norm and PNormP divides by p.",
                    recording=dict(jax_enable_x64=True, jax_version=jax.__version__, seed=0, coordinate=dimension))
        corpus.add(case, [provenance("ott", path, name)],
                   "Ran pinned upstream test/fixture with JAX x64 and key(0); recorded the installed OTT quantile solver's complete coordinate plan and cost.",
                   1e-10, "Existing ot-wasm 1-D oracle gate; no iterative error.")


path = "tests/solvers/linear/univariate_test.py"
tests = module(path)
test = tests.TestUnivariate()
for fn, exponent, scale in [(costs.Euclidean(), 1, 1), (costs.SqEuclidean(), 2, 1),
                            (costs.SqPNorm(1.5), 2, 2), (costs.PNormP(2.2), 2.2, 2.2)]:
    local = observe(test.test_solvers_match, jax.random.key(0), fn)
    record_1d(local["x"], local["y"], None, None, exponent, path, f"TestUnivariate.test_solvers_match[{type(fn).__name__}]", fn, scale)
test.initialize.__wrapped__(test, jax.random.key(0))
for exponent, name in [(1, "test_cdf_distance_and_scipy"), (2, "test_cdf_distance_and_sinkhorn"),
                       (1.8, "test_cdf_distance_and_sinkhorn")]:
    fn = costs.SqEuclidean() if exponent == 2 else costs.PNormP(exponent)
    record_1d(test.x, test.y, test.a, test.b, exponent, path, f"TestUnivariate.{name}", fn, 1 if exponent == 2 else exponent)
record_1d(test.x, test.y, None, None, 1, path, "TestUnivariate.test_cdf_distance_and_scipy uniform", costs.PNormP(1))

path = "tests/solvers/linear/sinkhorn_diff_test.py"
tests = module(path)
test = tests.TestSinkhornGradGrid()
for name in ["test_diff_sinkhorn_x_grid_x_perturbation", "test_diff_sinkhorn_x_grid_weights_perturbation"]:
    for lse in (False, True):
        local = observe(getattr(test, name), jax.random.key(0), lse_mode=lse)
        geom = grid.Grid(x=local["x"], epsilon=1.0)
        out = linear.solve(geom, a=local["a"], b=local["b"], lse_mode=lse,
                           threshold=1e-13, max_iterations=100000)
        assert out.converged
        mesh = np.meshgrid(*[np.asarray(v) for v in local["x"]], indexing="ij")
        coordinates = np.stack([axis.ravel() for axis in mesh], axis=1)
        matrix = np.sum((coordinates[:, None, :] - coordinates[None, :, :]) ** 2, axis=2)
        dense = geometry.Geometry(cost_matrix=jnp.asarray(matrix), epsilon=1.0)
        plan = np.asarray(dense.transport_from_potentials(out.f, out.g))
        from harvest import provenance
        case = dict(id=f"grid-{name.removeprefix('test_diff_sinkhorn_x_grid_')}-{int(lse)}", kind="sinkhorn",
                    input=dict(a=np.asarray(local["a"]).tolist(), b=np.asarray(local["b"]).tolist(),
                               M=matrix.ravel().tolist(), reg=1),
                    expected=dict(plan=plan.ravel().tolist(), cost=float(np.sum(plan*matrix)), mass=float(plan.sum())),
                    recording=dict(jax_enable_x64=True, jax_version=jax.__version__, seed=0,
                                   threshold=1e-13, max_iterations=100000, lse_mode=lse),
                    scope_note="The concrete grid primal subproblem is covered; upstream autodiff assertions are outside the API.")
        corpus.add(case, [provenance("ott", path, f"TestSinkhornGradGrid.{name}")],
                   "Executed the upstream test, captured its concrete grid and weights, and recorded installed OTT's full primal plan with tightened stopping.",
                   1e-8, "Existing balanced Sinkhorn cost/plan oracle gate, not bitwise comparison of iterations.")

for path, name, reason in [
    ("tests/geometry/costs_test.py", "TestCostFn.test_cosine", "No cosine pairwise-cost API."),
    ("tests/geometry/costs_test.py", "TestBuresBarycenter.test_bures", "No Gaussian/Bures covariance barycenter API."),
    ("tests/solvers/linear/sinkhorn_diff_test.py", "autodiff and implicit Jacobian assertions", "No differentiation API; only the finite grid primal inputs above are converted."),
    ("tests/solvers/linear/continuous_barycenter_test.py", "continuous barycenter examples", "No moving/free-support barycenter API."),
    ("tests/solvers/linear/sinkhorn_lr_test.py", "low-rank factorization assertions", "No low-rank solver API."),
]:
    corpus.exclude(path, name, reason)
summary = corpus.finish()
write(HERE / "ott-summary.json", summary)
print(summary)
