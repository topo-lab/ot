# Memory fit estimates

Messages report committed WebAssembly pages, including allocator free space.
They do not call that live memory usage. Exact bytes stay in `requestedBytes`,
`committedBytes`, `limitBytes` and `allocationLimitBytes`; `inUseBytes` is null.

Stage telemetry is allocation-free: a relaxed atomic store to one shared phase
word at large-stage entry. On the supported unshared wasm target this is a plain
`i32.store`, not a hardware atomic instruction or JS callback. Only allocation
failure snapshots the phase into the fixed allocator record. Stage calls compile
out on native. Phase `allocator` is reserved for an unattributed allocation.
Input/result transfers remain `input-copy`/`output-copy`.

An estimate describes retrying in a fresh instance with retained handles discarded,
with all other parameters unchanged except the explicitly estimated size. It is
not an admission check or a promise for arbitrary data. `estimatedMaxInput` is an
integer in `estimateUnit`; matrix/grid retry dimensions are in
`estimatedInputShape`. For barycenters the estimate changes support size n and
keeps the number k of histograms fixed. `estimateMethod` records the model or
why one was omitted. Per-buffer `capacityEstimate.maximumElements` is a ceiling
for that buffer alone. The older equal-pairwise `maximumEqualSamples` field keeps
its distinct 75%-headroom model; the whole-input estimate below uses 50%.

Let H = module maximum minus initial committed bytes and B = H/2. Invert the
working-set model below by binary search. Also scale the failing size N by
`min(1, (B/(committedBytes+requestedBytes))^(1/g),
(allocationLimitBytes/requestedBytes)^(1/g))`, where g is the characteristic
storage growth degree. The committed/requested sum is conservative observed
pressure, not an exact live peak (realloc can count an old buffer twice). Take
the smaller result, cap by a compatible measured benchmark reference when one
exists, and round down. Grid axes round down individually, then their product
is reported. No empirically unmeasured case is called a benchmark result.

| Export and supported regime | Growth law and working-set allowance in bytes | Benchmark cross-check |
|---|---|---|
| `pairwiseCost` | 8nm + 8(dn+2dm+m), fixed dimension d and m/n. g=2. | Not measured. |
| `emd`, `emdVerify`, `sinkhorn`, `sinkhornUnbalanced` | O(nm+n+m); conservative allowance 64nm+512(n+m), fixed m/n. g=2. | EMD defaults and default log Sinkhorn with reg=.1, tol=1e-6, maxIter=10000, epsilonScaling=.5: 8192 per side at 4 GiB, uniform masses and unit-square squared costs. Verification/unbalanced have no matching measurement. |
| `sinkhornPlan` | 24nm+512(n+m), input cost, potentials and output plan, fixed m/n. g=2. | Not measured. |
| `sinkhornDivergence` | 32(nm+n^2+m^2)+512(n+m), three costs, fixed m/n. g=2. | Not measured. |
| `barycenter` | 64n^2+64nk, k histograms fixed. g=2. | Not measured. |
| `entropicGromovWasserstein` | 128(n^2+m^2+nm)+512(n+m), fixed m/n. g=2. | Not measured. |
| `wasserstein1d` | Linear sorting memory, not n log n memory: (64+8)(n+m), fixed m/n. g=1. Time remains O((n+m) log(n+m)). | 67108864 samples/side at 4 GiB, uniform unit interval, p=1. |
| `slicedWasserstein` | (80+8d)(n+m)+8*projectionElements. Directions are processed one at a time. g=1. | 33554432 per side at 4 GiB, uniform unit square, p=2, four axis directions. |
| `randomDirections` / first direction batch | 16*d*rows+64*d; vary rows at fixed d. g=1. Later streaming calls without d omit. | Not measured. |
| `GpuMatmul` CPU path | 4(nm+k(n+m)), fixed inner dimension k and m/n. g=2. GPU device memory is outside this contract. | Not measured. |
| `diagramWasserstein` in both packages | O((n+1)(m+1)), finite counts bounded by total pairs; allowance 64(n+1)(m+1)+512(n+m). g=2. The existing 16777216-entry cap still applies. | 2048 finite pairs/diagram at 2 GiB for uniform birth–death pairs, order 2, internalP Infinity. |

References are the largest successful **doubling-ladder** inputs, with a 60 s
budget, not exact memory maxima. When rescaled to another maximum, they are a
model cross-check, not a new measured capacity. Uniform-data labels are retained
in `capacityReference.parameters`. References are never selected solely from an
export name when size-driving parameters differ.

## Exports that omit whole-input estimates

| Exports | Reason |
|---|---|
| `diagramBottleneck` | Its working memory depends on the matching structure of the two diagrams, not just their sizes. |
| `GpuSinkhorn`, GPU buffers of `GpuMatmul` | Device memory has its own contract: a buffer above the device's limit is a `RangeError` without a code. |
| `load`, `unload`, `isLoaded`, `version`, `pointCloud` and other JS utilities | No numerical wasm buffer to estimate. |

An export outside the table above still uses named copy/algorithm/result stages
and preserves exact bytes. An omitted estimate says why in `estimateMethod`; it
does not substitute a single-buffer ceiling for an end-to-end guarantee. The
small-limit regression suite retries every export that emits a whole-input
estimate and checks recovery.
