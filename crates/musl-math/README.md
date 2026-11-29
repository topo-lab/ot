# topolab-musl-math

`exp`, `log`, `pow` and `hypot` of musl 1.2, ported to Rust operation for operation, so that they give the same bits on every target.

Rust's `f64::exp`, `ln`, `powf` and `hypot` call the platform's libm natively and compiler_builtins' libm on `wasm32-unknown-unknown`. Those results differ from musl's by one ulp on about 10 % of arguments for `exp` and `pow`, 2 % for `log` and 13 % for `hypot`. topolab-tda and topolab-ot use this crate so that native and WebAssembly builds return identical diagrams and distances.

```rust
use topolab_musl_math::{exp, hypot, log, pow};

assert_eq!(exp(0.0), 1.0);
assert_eq!(log(1.0), 0.0);
assert_eq!(pow(2.0, 10.0), 1024.0);
assert_eq!(hypot(3.0, 4.0), 5.0);
```

No dependencies. Floating-point exceptions are not modelled, only the values.

## Licence

MIT (LICENSE). The routines are ported from musl (MIT) and from Arm Limited's optimized-routines (MIT); THIRD_PARTY_LICENSES.md has the notices.
