# Unreleased 0.3 memory-error migration

## Allocation-error fields (unreleased)

Covered allocation failures now throw `RangeError` with `code: 'TOO_LARGE'`
and `details`, typed by the exported `CapacityError` and `CapacityDetails`
interfaces. Test the code rather than matching the message. Do not catch
all `RangeError`s as memory failures: argument checks also use that class.

```ts
try {
  // Call a computation.
} catch (error) {
  if (error instanceof RangeError && 'code' in error && error.code === 'TOO_LARGE') {
    const capacity = error as import('@topolab/ot-wasm').CapacityError;
    console.log(capacity.details.requestedBytes, capacity.details.input);
  } else {
    throw error;
  }
}
```

`inUseBytes` is `null`: committed wasm pages do not measure live allocator
usage. `limitBytes` is the module maximum; `allocationLimitBytes` also accounts
for Rust's single-vector address limit. `capacityEstimate` explains its own
method. A buffer-only ceiling is not an estimate of a complete problem's
capacity. For converted refusals the loaded instance remains usable. Other
internal allocation failures can still abort; this is a partial migration.

Native plan materialization now returns `Result<Vec<f64>, OtError>` from
`SinkhornResult::plan`, `UnbalancedResult::plan`, and `plan_from_potentials`.
The JavaScript plan API keeps its return type and throws on a refused allocation.
`OtError::Allocation` contains `phase` and `requested_bytes`; its construction
and its `Display` implementation allocate no diagnostic string.

The 1D transport merge reads values and indices from the sorted support
buffers directly; it does not allocate separate index copies. On wasm32,
the equal-size peak-buffer estimate uses 64 bytes per sample pair for 1D
transport and `16 * dimension + 64` for sliced transport, plus its fixed
allowance. These are fresh-instance models, not admission guarantees.
