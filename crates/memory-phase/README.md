# topolab-memory-phase

Allocation helpers for engines that also run as 32-bit WebAssembly. This is a support crate of topolab-tda and topolab-ot.

- Buffer sizes are computed in 64 bits, so a request that cannot exist on wasm32 is reported as too large instead of overflowing.
- On wasm32, a single word records the stage the engine is in. When an allocation fails, the error can say which stage ran out of memory.

On native targets the stage functions compile to nothing.

## Licence

MIT (LICENSE).
