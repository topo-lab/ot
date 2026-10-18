# WebAssembly memory behavior

## Allocation refusals under development

Covered allocation failures throw a `RangeError` with `code === 'TOO_LARGE'`
and `details`. A handled refusal leaves the instance usable: a smaller call
can succeed immediately, without `load()`.

`details` contains `function`, `phase`, `requestedBytes`, `input`,
`parameters`, `committedBytes`, `limitBytes`, and `allocationLimitBytes`.
`requestedBytes` is the capacity requested for the failing buffer, not the
extra bytes of a realloc. `committedBytes` is the current linear-memory
buffer size. It includes freed allocator space. It is not live usage;
`inUseBytes` is therefore `null`. `limitBytes` is the module's declared wasm
maximum. Rust wasm32 vectors also require each allocation to fit
`isize::MAX`; `allocationLimitBytes` records that smaller ceiling.

`capacityEstimate.maximumElements`, when present, is the absolute element
ceiling for one buffer alone. It excludes the other buffers and allocator
fragmentation; it does not promise that an entire call fits. For equal-sized
1-D and sliced-OT supports, `maximumEqualSamples` instead gives a fresh-instance
peak-buffer estimate with its assumptions in `capacityEstimate.method`.
These estimates concern wasm memory, not the JavaScript heap or available host RAM.

Use fewer points, samples or cells, or lower the filtration threshold or
dimension. A native Rust build has no wasm32 address-space limit, but can
still fail an allocation. The new fallible reservations return a Rust error
on that failure. Error construction still needs a small amount of memory.
An OS kill or a JavaScript engine terminating the host process is not a
catchable package error.

This work is incomplete. Internal allocations outside the converted paths
can still abort. A JavaScript or native allocation failure is not yet
recoverable through every export. Do not interpret the new error as a
package-wide no-crash guarantee.

Converted paths: numerical wasm-bindgen input copies; returned-vector
copies in that glue; pairwise cost buffers; 1-D sorting and sliced projection
buffers; EMD's retained input scratch; and balanced/unbalanced Sinkhorn
workspaces, fallback buffers and native plan materialization. Network simplex,
diagram-distance builders, barycenters, outer Gromov–Wasserstein buffers,
GPU drivers, JavaScript conversions and some binding result packing still
need a complete audit. Native allocation failures use `OtError::Allocation` with
`phase` and `requested_bytes`. Constructing this variant does not allocate a string. The wasm bridge formats the contextual message in JavaScript.

Sinkhorn's stabilized and dense solvers, underflow fallback, log-weight caches,
result potentials and plan materialization now use fallible reservations.
Native `SinkhornResult::plan`, `UnbalancedResult::plan`, and
`plan_from_potentials` return `Result<Vec<f64>, OtError>`.
Numerical operations and ordering are unchanged. This does not cover all
other solvers' internal buffers.

The 1D transport merge reads values and indices from the sorted support
buffers directly; it does not allocate separate index copies. On wasm32,
the equal-size peak-buffer estimate uses 64 bytes per sample pair for 1D
transport and `16 * dimension + 64` for sliced transport, plus its fixed
allowance. These are fresh-instance models, not admission guarantees.
