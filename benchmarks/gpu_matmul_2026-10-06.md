# GpuMatmul, 2026-10-06 (branch feat/gpu-matmul)

> **Status.** An in-repo measurement, made before the pipeline benchmark's rule of comparing with the fastest
> measured configuration of every other package, and not independently reviewed. It is history, not a current
> claim: the reviewed results are the pipeline benchmark report's Stage S and Stage M, summarised in the README
> (Speed). The ratios below compare with the competitor's settings of the day, which were not always its fastest.

Machine: Apple M2 Ultra (60-core GPU, about 21.5 TFLOP/s f32 peak), macOS;
headless Chrome 154 (WebGPU on Metal); Node 24.4.0; Python 3.13 with NumPy
2.1.3 (OpenBLAS 0.3.29, one thread) and torch 2.12.1 (MPS). Other work kept
the 1-minute load average at 11–44 during these measurements (an Android
emulator, iOS and visionOS simulators, builds), and a visionOS simulator was
rendering on the same GPU. Every comparison below interleaves its sides.

## What changed

- **wasm below the GPU round trip.** Products of at most 2·180³ flops run in
  wasm (`ot_core::linalg::matmul_f32`, the register-tiled f32 kernel GW
  already used; bit-identical to the naive f32 loop).
- **Kernel.** `gpu/matmul.wgsl`: a 64-thread workgroup computes a 32×64 tile,
  each thread 4×8 in eight vec4 accumulators; A is staged as vec4 along k;
  rows are padded with zeros to whole vec4 (row strides `lda`, `ldb`, `ldc`).
- **Transfers.** One upload staging buffer, mapped again right after each
  call submits its copies; the result array is allocated and written during
  the GPU work.
- **Resident matrices.** `GpuMatrix`, `upload` / `product` / `read` / `sync`.

## Kernel time (`benchmarks/gpu_matmul/run.mjs`)

GPU time of one dispatch (timestamp queries, median of 30), n×n·n×n; "call"
is one dispatch plus `onSubmittedWorkDone`, the cost of `product` + `sync`
on resident matrices. Load average 11.

| n | 661bc20 kernel | shipped kernel | subgroup matrix 64×128 | subgroup matrix 64×32 |
|---|---|---|---|---|
| 256 | 0.077 ms, 0.44 TFLOP/s | 0.037 ms, 0.91 | 0.067 ms, 0.50 | 0.038 ms, 0.88 |
| 512 | 0.158 ms, 1.70 | 0.094 ms, 2.84 | 0.140 ms, 1.92 | 0.073 ms, 3.68 |
| 1024 | 0.511 ms, 4.20 | 0.381 ms, 5.64 | 0.342 ms, 6.28 | 0.241 ms, 8.93 |
| 2048 | 3.33 ms, 5.16 | 2.15 ms, 8.01 | 1.62 ms, 10.62 | 1.63 ms, 10.54 |
| 4096 | 26.8 ms, 5.13 | 16.4 ms, 8.36 | 11.3 ms, 12.14 | 12.6 ms, 10.91 |
| call, n = 2048 | 3.64 ms | 2.45 ms | 1.90 ms | 1.90 ms |
| call, n = 4096 | 27.0 ms | 16.8 ms | 11.6 ms | 13.1 ms |

Back to back (several dispatches per submit, `mmk` harness) the shipped
kernel ran at 6.3 TFLOP/s at n = 1024 and 8.4–8.6 at 4096; a single
dispatch after a wait starts on a GPU that has clocked down.

torch on MPS (device tensors, synchronised) took 1.30 ms at n = 2048 and
8.08 ms at 4096 in the size sweep (13 and 17 TFLOP/s): Apple's kernel
uses the GPU's simdgroup matrix instructions.

### What was tried for the portable kernel (n = 2048, GPU time)

| variant | TFLOP/s |
|---|---|
| 661bc20: 64×64 tile, 16×16 threads, 4×4 per thread, scalar loads | 5.0–5.3 |
| same with vec4 global loads | 5.7 |
| + B staged as vec4 | 5.9 |
| + A staged as vec4 along k, k-quad loop kept a loop | 7.4 |
| same, 32×64 tile, 4×8 per thread, 64 threads (shipped) | 7.8–8.0 |
| 45 tile shapes (BM 16–128, BN 32–128, 4×4 to 8×8 per thread, BK 16/32) | 3.1–8.0 |
| k-quad loop unrolled | 4.5 (half the speed) |
| 8×8 per thread, 128×128 tile | 2.2–3.0 (registers) |
| register prefetch of the next tile | 7.6 |
| two workgroup buffers | 6.5 (BK 16), 7.0 (BK 8) |
| grouped (swizzled) workgroup order, groups of 4–32 rows | 7.5 |
| no bounds checks (full tiles only) | 8.3 |
| A shared by `subgroupShuffle` instead of workgroup memory (`subgroups`) | 3.2 |
| A staged transposed (k-major) through a 4×4 register transpose | 2.1–4.3 |

Two traps found on the way. Threads that write different components of one
workgroup `vec4` race (Tint turns the component store into a read-modify-write
of the vector), so every workgroup store writes a whole vec4. And the Metal
compiler is sensitive to form: the shipped kernel issues the six global loads
of a k-step before the first workgroup store and bounds the k-loop by a step
count read once; the same kernel with each load followed by its store
measured 7.1–7.2 TFLOP/s, and with `k0 < D.k` as the loop condition 7.3–7.5
(reading every dimension into a local first: 7.5).

`chromium-experimental-subgroup-matrix` (f32 8×8×8 on this adapter) is
exposed only with `--enable-unsafe-webgpu`; it is measured here and not
shipped. Over 76 shapes its best is 10.6 TFLOP/s at n = 2048 (fragments
loaded straight from storage; staging through workgroup memory: 10.25) and
12.1–12.4 at 4096.

## Transfers in Chrome (`queue.writeBuffer` against a mapped staging buffer)

Wall time until the GPU has the data (or the host has it back), medians:

| bytes | writeBuffer | staging buffer mapped per call | readback: map | readback: map + copy into a new array |
|---|---|---|---|---|
| 1 MB | 0.47 ms | 0.37 ms | 0.28 ms | 0.39–0.41 ms |
| 4 MB | 0.74 ms | 0.62 ms | 0.46 ms | 0.88–0.90 ms |
| 16 MB | 2.75 ms | 1.31 ms | 1.10 ms | 2.62 ms |
| 64 MB | 10.1 ms | 4.55 ms | 2.73 ms | 8.5–8.7 ms |

Floors: an empty submit and `onSubmittedWorkDone` 0.08 ms; a mapped readback
0.22 ms; a compute dispatch and `onSubmittedWorkDone` 0.25 ms (5–10 µs of it
on the JS side, so caching bind groups or uniforms would not help).
Most of the copy into a new array is the first write to fresh memory: written
once during the GPU work, the copy after the map takes 0.77 ms for 16 MB.
At n = 2048 a host-array call now spends 0.67 ms writing both inputs into the
mapped staging buffer, 5.0 ms from the submit until the result is mapped
(2.2 ms of it the kernel; Chrome copies the staging buffer into the GPU
process at unmap and the result back at map) and 0.77 ms copying it out.

## wasm path (`ot_core::linalg::matmul_f32`)

f32 register tiles in wasm (Node 24, GFLOP/s, kernel alone):

| n | 2×16 (shipped) | 3×16 | 4×8 | 6×8 | 4×12 | 4×16 | 8×8 |
|---|---|---|---|---|---|---|---|
| 8 | 3.1 | 3.1 | 12.0 | 11.4 | 3.0 | 3.1 | 7.4 |
| 32 | 41.7 | 40.7 | 37.0 | 35.9 | 12.9 | 16.7 | 13.7 |
| 128 | 45.9 | 45.4 | 40.9 | 39.9 | 27.6 | 17.8 | 14.7 |
| 512 | 46.8 | 46.7 | 42.2 | 41.8 | 39.1 | 17.8 | 14.6 |

At n = 8 the 2×16 tile leaves every column to its row-axpy remainder loop.
Measured fixes and their cost in shipped wasm (CI's binaryen 123): a 4×8
kernel for m < 16 (n = 8 call 0.69 → 0.45 µs in Chrome), +2,031 B; a k×4
zero-padded remainder panel (n = 24–100 1.7–2× faster, n = 8 unchanged),
+1.8 KB; the full tiles on a zero-padded last panel, +4.8 KB (or 10–20%
slower full panels when the narrower store shares their function in V8). None
is shipped: the build is at 259,026 B of 262,144 with binaryen 123.

A call from JS also pays for its copies: in Chrome, allocating the returned
Float32Array alone costs 0.26 µs at 8×8 and 0.57 µs at 32×32 (V8 keeps typed
arrays over 64 bytes off-heap); NumPy allocates its result for less.

Crossover (Chrome, `multiply`, square n, medians): wasm 0.11 / 0.21 / 0.36 /
0.56 / 0.83 ms at n = 128 / 160 / 192 / 224 / 256; GPU 0.34 / 0.35 / 0.38 /
0.37 / 0.42 ms. Default: wasm up to 2·180³ flops.

## Size sweep (`python_comparison`, 3 interleaved rounds, medians, load 14–22)

ot-wasm per call; ratio = Python median ÷ ot-wasm median (above 1 ot-wasm is
faster), before (661bc20, same run, same Python timings) → after.

| n | `multiply` 661bc20 | `multiply` now | NumPy f64 | ratio | torch MPS host arrays | ratio | torch MPS device tensors | ratio (`multiply`) | `product` (resident) | ratio (`product`) |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 0.338 ms | 0.78 µs | 0.76 µs | 0.0023 → 0.98 | 0.539 ms | 1.6 → 689 | 0.282 ms | 0.83 → 360 | 0.252 ms | 1.12 |
| 32 | 0.334 ms | 2.64 µs | 2.43 µs | 0.0073 → 0.92 | 0.521 ms | 1.56 → 197 | 0.199 ms | 0.60 → 75.5 | 0.275 ms | 0.73 |
| 128 | 0.427 ms | 0.111 ms | 0.112 ms | 0.26 → 1.01 | 0.732 ms | 1.72 → 6.6 | 0.205 ms | 0.48 → 1.85 | 0.288 ms | 0.71 |
| 256 | 0.621 ms | 0.437 ms | 0.780 ms | 1.26 → 1.79 | 0.642 ms | 1.03 → 1.47 | 0.269 ms | 0.43 → 0.62 | 0.321 ms | 0.84 |
| 512 | 1.38 ms | 0.598 ms | 5.90 ms | 4.27 → 9.87 | 0.696 ms | 0.50 → 1.16 | 0.246 ms | 0.18 → 0.41 | 0.379 ms | 0.65 |
| 1024 | 3.00 ms | 1.64 ms | 44.1 ms | 14.7 → 27 | 1.11 ms | 0.37 → 0.68 | 0.382 ms | 0.13 → 0.23 | 0.644 ms | 0.59 |
| 2048 | 11.2 ms | 6.03 ms | 340 ms | 30.2 → 56.4 | 3.04 ms | 0.27 → 0.50 | 1.30 ms | 0.12 → 0.22 | 2.56 ms | 0.51 |
| 4096 | 57.7 ms | 27.6 ms | 2,715 ms | 47.1 → 98.5 | 12.4 ms | 0.22 → 0.45 | 8.08 ms | 0.14 → 0.29 | 16.9 ms | 0.48 |

`multiply` takes host arrays and returns one (wasm up to n = 180 here, the
GPU above); `product` multiplies matrices already on the GPU and waits for
the GPU, the like-for-like counterpart of torch's device tensors (which
torch synchronises after every call). An earlier run of the same sweep at
load 20–38 gave the same picture (n = 8 and 32 against NumPy: 0.82 and 0.87).

## What still loses, and why

- **wasm against NumPy at n = 8–128: a tie** (0.92–1.01). Wasm SIMD128 has
  no fused multiply-add, so f32x4 does 4 flops per two instructions, the rate
  of OpenBLAS's f64x2 FMA (both ~45–49 GFLOP/s on one core); at n = 8 and 32
  the call itself costs more than NumPy's (two input copies, an off-heap
  result array). The comparison is with NumPy's float64 product, the
  harness's counterpart; its float32 product (sgemm, NEON FMA) runs at
  88–98 GFLOP/s from n = 128 and takes 0.048 ms at n = 128, 0.43× of wasm's
  time. Only relaxed SIMD (`f32x4.relaxed_madd`, not in Safari) would close it.
- **torch with host arrays from n = 1024** (0.45–0.68). Chrome copies every
  upload into the GPU process and every readback out of it; on unified
  memory torch copies at memcpy speed. At n = 2048 the copies alone (5.0 ms
  of submit-to-map less the 2.2 ms kernel, plus 0.8 ms copying out) exceed
  torch's whole call (3.0 ms).
- **torch on device tensors** (resident `product`: 0.48–0.84 from n = 32;
  1.12 at n = 8). Below n = 512 both sides are latency-bound (a synchronised
  dispatch costs 0.25 ms through Chrome, torch 0.20–0.28 ms). Above, MPS's
  kernel is 1.7–2× faster than the portable one: it uses simdgroup matrix
  instructions, which WGSL reaches only through
  `chromium-experimental-subgroup-matrix`. That path would give a resident
  call of 1.90 ms at n = 2048 and 11.6 ms at 4096 (0.68× and 0.70× of torch),
  so it does not win either.
