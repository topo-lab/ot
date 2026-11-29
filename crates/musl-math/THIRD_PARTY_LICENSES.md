# Third-party notices

`topolab-musl-math` is MIT (see LICENSE). Its routines are ported from musl
and from Arm Limited's optimized-routines; their notices follow.

## Code derived from musl and Arm optimized-routines (MIT)

This crate: `exp`, `log`, `pow` and `hypot` of musl 1.2 (the libm
Emscripten links), ported operation for operation from musl's `src/math`.
`exp.c`, `pow.c`, `log.c`
and the tables
of `exp_data.c`, `pow_data.c` and `log_data.c` (`src/data.rs`, generated from
them) are Szabolcs Nagy's routines from Arm Limited's optimized-routines, in
musl under "Copyright (c) 2018, Arm Limited. SPDX-License-Identifier: MIT"
(musl's COPYRIGHT: "Copyright © 2017-2018 Arm Limited ... licensed under
extremely permissive terms"); `hypot.c` is musl's own. Both under musl's MIT
licence:

```
Copyright © 2005-2020 Rich Felker, et al.
Copyright (c) 2018, Arm Limited (exp.c, pow.c, log.c and their data)

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

