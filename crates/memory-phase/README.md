# topolab-memory-phase

Allocation helpers for engines that also run as 32-bit WebAssembly. This is a support crate of topolab-tda and topolab-ot.

- Buffer sizes are computed in 64 bits, so a request that cannot exist on wasm32 is reported as too large instead of overflowing.
- On wasm32, a single word records the stage the engine is in. When an allocation fails, the error can say which stage ran out of memory.

Only `SINGLE_ALLOCATION_LIMIT`, `excess_bytes`, `capacity_overflow` and the `capacity_*` macros exist on every target. The stage functions (`set`, `get`), the capacity hook and record (`install_capacity_hook`, `capacity_record`) and the checked allocation helpers the macros call (`checked_count`, `with_capacity`, `count_for_value`, `check_reserve`, `count_for_vec`, `collect`) exist only on wasm32; on other targets the macros expand to the plain `Vec` calls.

## Licence

MIT (LICENSE).
