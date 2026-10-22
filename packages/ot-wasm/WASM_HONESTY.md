# WebAssembly memory behaviour

## WebAssembly allocation failure and recovery

Every engine call is guarded, including the CPU preprocessing calls the WebGPU
solver uses. A wasm-only global allocator delegates to Rust's current `System`
allocator. On a null allocation or realloc it writes requested bytes, alignment,
function id, current large-stage id and committed wasm pages into a fixed static
record before Rust aborts with `unreachable`. No string or heap allocation is
needed to write the record. Core numerical algorithms retain their ordinary
allocations.

The JavaScript call boundary reads that record from the trapped instance,
replaces the instance synchronously using its already compiled
`WebAssembly.Module`, and throws `RangeError` with `code: 'TOO_LARGE'`.
Recovery does not fetch or compile the module again. The next small call works
without `load()`. A trap with an empty allocation record is an internal `Error`
with the original `WebAssembly.RuntimeError` as its cause, after recovery. All
raw instance handles become invalid; old finalizers cannot free pointers in the
replacement instance. Already copied results survive.

`CapacityError.details` includes `function`, `phase`, `requestedBytes`, `input`,
`parameters`, `memoryBytes`, `committedBytes`, `limitBytes` and
`allocationLimitBytes`. Recorded allocator failures additionally give `alignment`.
Phase `allocator` means the precise internal structure is unknown; the named
phases are `input-copy`, `output-copy`, `input validation`, `cost matrix`,
`transport plan`, `transport solver`, `sorted samples`, `projections`,
`directions` and `result`. `requestedBytes` is the requested total buffer
capacity, including on realloc. `memoryBytes` and `committedBytes` are committed
linear memory, including freed allocator space; live usage is unknown. The error
message states both the module maximum (4 GiB in this build) and, when relevant,
the wasm32 per-allocation ceiling (`isize::MAX`, 2,147,483,647 bytes).
`functionId`, `phaseId`, `recoveryMilliseconds` and `inUseBytes` (always `null`)
are internal diagnostics, not part of the stable API.

Input-copy reservations and checked result-copy failures can throw the same
error without replacing the instance. Messages use binary sizes such as
`1.00 GiB requested; 1.00 GiB committed (live usage unknown) of a 4.00 GiB maximum`;
exact byte counts remain in details.

Where a growth model is available, `details.estimatedMaxInput` is a rounded-down
fresh-instance estimate, labelled by `estimateUnit` and (for matrices)
`estimatedInputShape`. `estimateMethod` states the growth, failed-request scaling,
working-set allowance and exclusions. `capacityReference`, when present, is the
largest size a benchmark run completed at the explicitly labelled uniform-data
parameters. It is not a universal input limit. Discard retained handles before
retrying; fragmentation and later data-dependent reductions can lower capacity.
Tests execute every offered estimate in a real 64 MiB variant. A single-buffer
ceiling in `capacityEstimate` remains distinct from this estimate. See
[FIT_ESTIMATES.md](docs/FIT_ESTIMATES.md) for the per-export laws and omissions.

Native Rust allocation failure follows the OS: infallible allocation failure
aborts the process, and the OS may kill it. Existing fallible `Result` refusals
remain where already present; there is no package-wide native recovery promise.
Native builds have no wasm32 address-space limit. This contract covers a live
JavaScript host and WebAssembly memory exhaustion. It cannot recover an OS kill,
a JavaScript engine terminating on host heap exhaustion, or failure to allocate
even the replacement instance and its JavaScript error object. GPU device-memory
errors keep their own contract: a buffer above the device's limit is a
`RangeError` without a code. The wasm allocator record is for single-threaded,
unshared-memory builds.


## Input size limits

These are measured largest successful calls, not guaranteed limits. A doubling
ladder was run with a fresh process per size, a 60-second call budget after the
input was generated, and a 10,000,000 ceiling for sample and point counts in the
native build (native processes were stopped above 64 GiB resident memory) on the
Apple M2 Ultra described above, with Node v24.4.0, Chrome for Testing,
Playwright WebKit and native Rust. Sizes, costs and weights are stated in each
row; for sliced Wasserstein the size is the number of points on each side, and for
`wasserstein1d` the sample length.

| Workload and parameters | Node 24 | Chrome | WebKit | Native Rust |
|---|---:|---:|---:|---:|
| emd, n by n, weights 1/n, cost = squared Euclidean between two independent uniform clouds in the unit square [0,1]^2, maxPivots omitted (the default) | 8192 | 8192 | 8192 | 32768 |
| sinkhorn, same n by n cost and uniform weights as emd, reg 0.1, tol 1e-6, maxIter 10000 (the default), epsilonScaling 0.5 (the default), method log (the default), overrelaxation true (the default) | 8192 | 8192 | 8192 | 32768 |
| slicedWasserstein, two uniform clouds in the unit square [0,1]^2, p 2, four axis directions (1,0), (-1,0), (0,1), (0,-1). Size is the number of points on each side | 33554432 | 33554432 | 33554432 | 10000000 |
| wasserstein1d, two independent uniform samples in [0,1], p 1, weights omitted (uniform). The return value is W_1^1. Size is the sample length | 67108864 | 67108864 | 67108864 | 10000000 |

The next size tested in each runtime, and what stopped it:

| Workload | Node next size / stop | Chrome next size / stop | WebKit next size / stop | Native next size / stop |
|---|---|---|---|---|
| EMD | 16384 `TOO_LARGE` | 16384 `TOO_LARGE` | 16384 `TOO_LARGE` | 65536 timeout at 60000 ms |
| Sinkhorn | 16384 `TOO_LARGE` | 16384 `TOO_LARGE` | 16384 `TOO_LARGE` | 65536 killed at the 64 GiB resident-memory guard |
| Sliced Wasserstein | 67108864 `TOO_LARGE` | 67108864 `TOO_LARGE` | 67108864 `TOO_LARGE` | ceiling 10000000; returned ok |
| Wasserstein 1D | 134217728 `TOO_LARGE` | 134217728 `TOO_LARGE` | 134217728 `TOO_LARGE` | ceiling 10000000; returned ok |

At the next WebAssembly size the allocation fails, the instance is replaced and
`TOO_LARGE` is thrown (see Errors); the next small call works without `load()`.
Native sliced and one-dimensional sizes reached the measurement ceiling and
returned ok. Native infallible allocation failure follows the operating system
and can abort the process; the native crates make no package-wide recovery
promise.

## Checked WebAssembly capacity overflow

Large up-front vector reservations, repeated buffers, resizes and known-length
collections check their byte count before Rust constructs a wasm32 Layout.
The arithmetic is wide before multiplication or narrowing. A refusal records
requested bytes, alignment, phase and committed pages without allocating, then
uses the existing instance-recovery path. It reports `RangeError` with
`code: 'TOO_LARGE'`, `details.capacityOverflow: true`, and `allocationLimitBytes`
of 2,147,483,647 bytes as the single-allocation ceiling (or a lower module
maximum in `limitBytes`). Amortized reserves also check the capacity a `Vec` would
request after doubling. Unknown traps with neither record remain internal errors.
Existing native allocation calls and numerical fixtures are unchanged; native
infallible OOM may still abort.

The checked ceiling describes one buffer, not the whole live working set. A live
JS host and memory for recovery are still required; this does not promise
survival of host heap termination or an OS kill.
