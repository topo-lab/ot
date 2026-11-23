---
title: Platforms tested
description: The runtimes, browsers and GPUs the package was tested on, and the ones it was not.
---

## Requirements

- Node.js 20 or later.
- A browser with WebAssembly SIMD, bulk memory, reference types, multi-value and non-trapping float-to-integer conversion. These were first available in Chrome 96, Firefox 89 and Safari 16.4; those are the feature minimums, not tested versions.
- WebGPU, only for `GpuSinkhorn` and the experimental `GpuMatmul`.

## Tested

Every speed figure in these docs, and every test that compares bits, ran on one Apple M2 Ultra (macOS, arm64):

| Runtime                                               | What ran there                                                                                |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Native Rust                                           | Unit, property, validation and API tests; the native column of the input-size table           |
| Node 24.4                                             | The package's test suite with the built wasm; the Node pipeline timings; the input-size table |
| Headless Chrome with WebGPU (Metal)                   | The f32 parity checks of `GpuSinkhorn` against the f64 CPU solver                             |
| Chrome for Testing, Playwright WebKit                 | The input-size table                                                                          |
| Chrome 155                                            | The browser pipeline timings under [Performance](/concepts/performance/)                      |
| A linux/amd64 container under Rosetta on the same Mac | The package's test suite                                                                      |

Results are bit-for-bit reproducible where a statement says so (`randomDirections`, the diagram distances). That was checked on arm64 against an x86-64 recording, not on every platform.

## Not tested

Windows; Linux on x86-64 hardware (continuous integration is off); Android; Safari and Firefox on any platform; the iOS Simulator and physical iPhones and iPads; GPUs and drivers other than Apple's Metal in Chrome.

## Rosetta for Linux

Rosetta for Linux (Docker Desktop's linux/amd64 containers on Apple silicon) mis-executes two x86-64 patterns that V8 emits for f64x2 lane reads. The build reads every lane through an integer lane instead, which gives the same bits everywhere; no wrong value had been observed from this module there. x86-64 Node on macOS (macOS's own Rosetta) is not affected.
