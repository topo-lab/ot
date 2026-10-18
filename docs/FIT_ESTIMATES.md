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
the smaller result, cap by a compatible measured report-42 reference when one
exists, and round down. Grid axes round down individually, then their product
is reported. No empirically unmeasured case is called a report-42 result.

| Export and supported regime | Growth law and working-set allowance in bytes | Report-42 cross-check |
|---|---|---|
| `ripsPersistence`, points or dense matrix, Infinity, maxDim <= 1, coeff 2 | Edges at most n(n-1)/2; characteristic O(n^2). Allow 48n^2+8dn for points, 56n^2 for dense matrix. Later reduction is data dependent. | At maxDim 1, coeff 2, uniform unit cube d=3: 8192 points, 4096 matrix rows at 2 GiB. |
| `ripsComplex`, points or matrix, Infinity, maxSimplexDim <= 3 | At most sum(k=1..maxDim+1) C(n,k) simplices; allowance 64 bytes/simplex plus input. g=max(1,maxDim+1), or at least 2 with dense matrix input. | No corresponding report-42 measurement. |
| `cubicalComplex`, dimensions 1..3 | Cell count bounded by 3^d per voxel; allowance 32*3^d*voxels. g=1 in voxel count. | No corresponding complex measurement. |
| `cubicalPersistence`, dimensions 1..3, coeff 2, T or 2D V | Same 3^d voxel bound and allowance, fixed grid aspect ratio. Value-dependent reduction fill is not a hard linear-memory bound. | T and equal sides only: side 4096 (2D) or 128 (3D) at 2 GiB, uniform values, coeff 2. V has no matching reference. |
| `pairwiseCost` | 8nm + 8(dn+2dm+m), fixed dimension d and m/n. g=2. | Not measured in report 42. |
| `emd`, `emdVerify`, `sinkhorn`, `sinkhornUnbalanced` | O(nm+n+m); conservative allowance 64nm+512(n+m), fixed m/n. g=2. | EMD defaults and default log Sinkhorn with reg=.1, tol=1e-6, maxIter=10000, epsilonScaling=.5: 8192 per side at 4 GiB, uniform masses and unit-square squared costs. Verification/unbalanced have no matching measurement. |
| `sinkhornPlan` | 24nm+512(n+m), input cost, potentials and output plan, fixed m/n. g=2. | Not measured. |
| `sinkhornDivergence` | 32(nm+n^2+m^2)+512(n+m), three costs, fixed m/n. g=2. | Not measured. |
| `barycenter` | 64n^2+64nk, k histograms fixed. g=2. | Not measured. |
| `gromovWasserstein` | 128(n^2+m^2+nm)+512(n+m), fixed m/n. g=2. | Not measured. |
| `wasserstein1d` | Linear sorting memory, not n log n memory: (64+8)(n+m), fixed m/n. g=1. Time remains O((n+m) log(n+m)). | 67108864 samples/side at 4 GiB, uniform unit interval, p=1. |
| `slicedWasserstein` | (80+8d)(n+m)+8*projectionElements. Directions are processed one at a time. g=1. | 33554432 per side at 4 GiB, uniform unit square, p=2, four axis directions. |
| `randomDirections` / first direction batch | 16*d*rows+64*d; vary rows at fixed d. g=1. Later streaming calls without d omit. | Not measured. |
| `GpuMatmul` CPU path | 4(nm+k(n+m)), fixed inner dimension k and m/n. g=2. GPU device memory is outside this contract. | Not measured. |
| `diagramWasserstein` in both packages | O((n+1)(m+1)), finite counts bounded by total pairs; allowance 64(n+1)(m+1)+512(n+m). g=2. The existing 16777216-entry cap still applies. | 2048 finite pairs/diagram at 2 GiB for uniform births/lifetimes, order 2, internalP Infinity. |
| `persistenceLandscape` | Fixed pairs and first/last levels: 8G*(last-first+1+2min(last,16)+8)+64*pairElements. Vary grid points G, g=1. | Not measured. |
| `persistenceImage` | Fixed pairs and pixel aspect ratio: 32*pixels+64*pairElements. g=1 in pixels. | Not measured. |

References are the largest successful **doubling-ladder** inputs, with a 60 s
budget, not exact memory maxima. When rescaled to another maximum, they are a
model cross-check, not a new measured capacity. Uniform-data labels are retained
in `capacityReference.parameters`. References are never selected solely from an
export name when size-driving parameters differ.

## Exports that omit whole-input estimates

| Exports | Reason and growth information |
|---|---|
| Finite-threshold Rips, Rips representatives, higher-dimensional Rips persistence | Edge density, collapse effectiveness and reduced columns depend on distances and topology. Up to C(n,k) simplices and fill; n^2 does not bound later reductions. |
| `alphaComplex`, `alphaPersistence`, `delaunayCechComplex`, `cechComplex`, `cechPersistence`, `coupledAlphaComplex` | Triangulation/simplex output is data dependent (3D Delaunay can be quadratic); degeneracy, weighting and cutoff matter. No universal input fit from one failed allocation. |
| `kFoldCoverComplex`, `kFoldCoverPersistence` | Rhomboid output depends on geometry and k, then reduction fill. |
| `witnessComplex` | Witness/landmark neighborhood incidence and simplex output depend on distances, landmark count and relaxation. |
| Ellipsoid, wing and box builders/persistence; `ellipsoids`, `wings` | Neighborhoods, intersections and accepted simplices depend on geometry and solver parameters; later boundary fill also varies. |
| `persistence`, `prepareComplex`, prepared persistence, `getPersistentPairs`, `volumeOptimalCycles` | Explicit complex dimensions/incidences and reduced matrices depend on input structure; VOC also depends on the selected pair and optimization constraints. |
| `zigzagPersistence` | Active complex and interval state depend on the operation sequence, not just operation count. |
| `mapper` | Cover overlap, components and nerve output depend on lens values and distances. |
| `bettiCurve`, `bettiNumbers`, `longPairs` | Output shape/filtering and useful retry size need the diagram's dimensions/content, which the input-copy metadata does not retain. The isolated copied buffer has a ceiling, not a whole-pipeline fit. |
| `intervalApproximation`, `decomposeCL4`, `courseRank`, `ripsThinningLadder` | Boundary/ladder ranks, complexes and representations vary with data, course and field; matrix work can be quadratic in dimensions. |
| Catalogue/version/getter exports and EMD/direction error-string or metadata calls | No scalable independent numerical input, or creator context is insufficient to invert an allocation into a fitting whole input. |
| Load/unload/state, JS utilities and GPU-only work | No numerical wasm buffer to estimate; host/GPU memory has its existing contract. |

Every export still uses named copy/algorithm/result stages and preserves exact
bytes. An omitted estimate says why; it does not substitute a single-buffer
ceiling for an end-to-end guarantee. The small-limit regression suite retries
every export/regime that emits a whole-input estimate and checks recovery.
