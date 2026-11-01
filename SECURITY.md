# Security

## Reporting a vulnerability

Please report vulnerabilities privately, not in a public issue:

- through GitHub's private vulnerability reporting ("Report a vulnerability"
  under the repository's Security tab), or
- by email to security@topolab.ai.

Include the version or commit, a description of the problem and, if you can, a
small input that reproduces it. We reply to acknowledge the report and again
when a fix is available.

## Supported versions

topolab OT is not yet published to npm. Fixes go to the `main` branch and into
the next tagged build; earlier tags are not patched.

## Scope

In scope: the Rust crates (`crates/ot-core`, `crates/ot-wasm`), the compiled
WebAssembly and its JavaScript glue, the TypeScript package
(`packages/ot-wasm`) and the WGSL kernels, for example input that makes a
function hang, exhaust memory without an error, trap instead of throwing, or
make the GPU path leak buffers. A result that is numerically wrong but not a
safety problem is a bug: please open an ordinary issue.
