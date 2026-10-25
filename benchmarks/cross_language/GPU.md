# GPU capability and accuracy probe

No GPU speed ratio is reported. PyTorch 2.14.1 reports MPS available and CUDA
unavailable on this M2 Ultra. GeomLoss 0.3.1 and PyKeOps 2.3 install in the
isolated Python venv. The initial conda Python attempt loaded incompatible
OpenMP runtimes; the separate venv resolves that import failure.

KeOps uses C++/CUDA kernels ([official installation documentation](https://www.kernel-operations.io/keops/introduction/installation.html)).
Its online MPS attempt reported CPU-only fallback and exited with signal 11.
This is an observed failed configuration, not evidence about GPU performance.

GeomLoss's tensorized backend runs on MPS. `gpu_probe.py` uses the original
sweep's 2D point clouds, uniform weights, squared Euclidean costs and reg=0.05.
GeomLoss p=2 internally uses half the squared distance; blur=sqrt(0.025) and
doubled dual potentials align that convention. Debiasing is disabled. The
returned duals reconstruct the dense plan on MPS in f32; CPU f64 evaluates
its transport cost and maximum of the two marginal L1 errors. This comparison
checks the transport cost, not GeomLoss's regularized objective.

| Points | Best attempted scaling | Marginal L1 error | Absolute cost difference | Accepted? |
|---|---|---|---|---|
| 8 | 0.99 | 0.0021554 | 0.000224229 | False |
| 128 | 0.99 | 0.0018441 | 0.00014879 | False |
| 2048 | 0.99 | 0.000980761 | 3.41518e-06 | False |

Scaling schedules 0.5, 0.9 and 0.99 failed even the probe's relaxed 1e-4
marginal/cost gate (the CPU ranking uses 1e-6). Consequently no timings were
collected or ranked. These failures do not prove GeomLoss cannot reach matched
accuracy: further solver tuning or dual refinement is unfinished. topolab's
WebGPU path was not measured here. The earlier GPU matrix-product losses
are a different operation and are not reused as Sinkhorn evidence.

Reproduce after the shared setup and native driver build:

```bash
"$CROSS_ENV/python/bin/python" "$OT_HARNESS/gpu_probe.py" --env "$CROSS_ENV"
```

Raw attempts and capability versions are in `results/gpu-probe.json`.
