# Unreleased 0.3 memory-error migration

## Allocation errors (unreleased)

Catch `error.code === 'TOO_LARGE'` rather than matching text or treating every
`RangeError` as OOM. Import `CapacityError` and `CapacityDetails` for the typed
fields below. Applications no longer call `load()` after an engine trap;
instance handles must be recreated after recovery. Native API signatures are
unchanged from the pinned base.

## WebAssembly allocation failure and recovery

Every engine call is guarded, including main-module, Mapper, ladder and
CPU preprocessing calls used by WebGPU where those modules are present.
A wasm-only global allocator delegates to Rust's current `System` allocator.
On a null allocation or realloc it writes requested bytes, alignment, function
id, current large-stage id and committed wasm pages into a fixed static record before Rust aborts with
`unreachable`. No string or heap allocation is needed to write the record.
Core numerical algorithms retain their ordinary allocations.

The JavaScript call boundary reads that record from the trapped instance,
replaces the instance synchronously using its already compiled
`WebAssembly.Module`, and throws `RangeError` with `code: 'TOO_LARGE'`.
Recovery does not fetch or compile the module again. The next small call works
without `load()`. A trap with an empty allocation record is an internal `Error`
with the original `WebAssembly.RuntimeError` as its cause, after recovery.
Prepared complexes and all raw instance handles become invalid; old finalizers
cannot free pointers in the replacement instance. Already copied results survive.

`CapacityError.details` includes `function`, `phase`, `requestedBytes`, `input`,
`parameters`, `memoryBytes`, `committedBytes`, `inUseBytes`, `limitBytes` and
`allocationLimitBytes`. Recorded allocator failures additionally give `alignment`,
`functionId`, `phaseId` and `recoveryMilliseconds`. Phase `allocator` means the
precise internal structure is unknown. `requestedBytes` is the requested total
buffer capacity, including on realloc. `memoryBytes` and `committedBytes` are
committed linear memory, including freed allocator space; live usage is unknown,
so `inUseBytes` is `null`. The error states both the module maximum and, when
relevant, the wasm32 per-allocation ceiling (`isize::MAX`, 2,147,483,647 bytes).

Input-copy reservations and checked result-copy failures can throw the same
error without replacing the instance. Messages use binary sizes such as
`1.00 GiB requested; 1.00 GiB committed (live usage unknown) of a 2.00 GiB maximum`;
exact byte counts remain in details. Large-stage entry stores one phase id;
examples include `edge list`, `coboundary columns`, `Delaunay triangulation`,
`filtration`, `boundary matrix`, `cost matrix` and `transport plan`.

Where a growth model is available, `details.estimatedMaxInput` is a rounded-down
fresh-instance estimate, labelled by `estimateUnit` and (for grids/matrices)
`estimatedInputShape`. `estimateMethod` states the growth, failed-request scaling,
working-set allowance and exclusions. `capacityReference`, when present, is the
measured report-42 success for the explicitly labelled uniform-data parameters.
It is not a universal input limit. Discard retained handles before retrying;
fragmentation and later data-dependent reductions can lower capacity. Tests
actually execute every offered estimate in a real 64 MiB variant. Data-dependent
geometry, finite-threshold Rips and reductions without a fixed storage model
omit whole-input estimates and give the reason. A single-buffer ceiling in
`capacityEstimate` remains distinct from this estimate. See
[FIT_ESTIMATES.md](FIT_ESTIMATES.md) for the per-export laws and omissions.

Native Rust allocation failure follows the OS: infallible allocation failure
aborts the process, and the OS may kill it. Existing fallible `Result` refusals
remain where already present; there is no package-wide native recovery promise.
Native builds have no wasm32 address-space limit. This contract covers a live
JavaScript host and WebAssembly memory exhaustion. It cannot recover an OS kill,
a JavaScript engine terminating on host heap exhaustion, or failure to allocate
even the replacement instance and its JavaScript error object. JS-only input
materialization and GPU device-memory errors retain their existing contracts.
The wasm allocator record is for single-threaded, unshared-memory builds.


### Checked WebAssembly capacity overflow (report 51)

Large up-front vector reservations, repeated buffers, resizes and known-length
collections check their byte count before Rust constructs a wasm32 Layout.
The arithmetic is wide before multiplication or narrowing. A refusal records
requested bytes, alignment, phase and committed pages without allocating, then
uses the existing instance-recovery path. It reports `RangeError` with
`code: 'TOO_LARGE'`, `details.capacityOverflow: true`, and the single-allocation
ceiling of 2,147,483,647 bytes as `limitBytes` (or a lower declared module maximum).
`declaredMaxBytes` still identifies the module maximum. Amortized reserves also
check the capacity Vec would request after doubling. Unknown traps with neither
record remain internal errors. Existing native allocation calls and numerical
fixtures are unchanged; native infallible OOM may still abort.

The checked ceiling describes one buffer, not the whole live working set.
Geometry and zigzag still omit whole-input fit estimates because their later
allocations depend on the data. A live JS host and memory for recovery are still
required; this does not promise survival of host heap termination or an OS kill.

## Balanced Sinkhorn residual certification

`sinkhorn` now certifies the plan returned by `sinkhornPlan` from its exported
potentials, rather than an internal kernel representation. `marginalError` is
the sum of absolute row and column violations, accumulated sequentially in
index order. Kernel solves retain their established cost arithmetic. At tight
tolerances, rounding can change `iterations`, `converged`, potentials and cost. Failed
certificates continue within `maxIter`; no tolerance is loosened. The same
rule applies to symmetric solves, dense/log fallback and divergence components.
