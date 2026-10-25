# Cross-language comparison: results

> **Status.** An in-repo measurement, made before the pipeline benchmark's rule of comparing with the fastest
> measured configuration of every other package, and not independently reviewed. It is history, not a current
> claim: the reviewed results are the pipeline benchmark report's Stage S and Stage M, summarised in the README
> (Speed). The ratios below compare with the competitor's settings of the day, which were not always its fastest.

| Function | Size | Comparator | ms | vs wasm × | vs native × |
|---|---:|---|---:|---:|---:|
| emd | 8 | wasm | 0.000732915 | 1 | 1.47 |
| emd | 8 | native | 0.000499468 | 0.681 | 1 |
| emd | 8 | pot | 0.00301928 | 4.12 | 6.04 |
| emd | 8 | lemon | 0.0041973 | 5.73 | 8.4 |
| emd | 8 | R-transport | 0.158228 | 216 | 317 |
| emd | 128 | wasm | 0.164693 | 1 | 0.273 |
| emd | 128 | native | 0.602846 | 3.66 | 1 |
| emd | 128 | pot | 0.985603 | 5.98 | 1.63 |
| emd | 128 | lemon | 0.923007 | 5.6 | 1.53 |
| emd | 128 | R-transport | 1.53333 | 9.31 | 2.54 |
| emd | 2048 | wasm | 96.3856 | 1 | 1.02 |
| emd | 2048 | native | 94.1958 | 0.977 | 1 |
| emd | 2048 | pot | 329.596 | 3.42 | 3.5 |
| emd | 2048 | lemon | 603.682 | 6.26 | 6.41 |
| emd | 2048 | R-transport | 413 | 4.28 | 4.38 |
| sinkhorn | 8 | wasm | 0.0178516 | 1 | 1.48 |
| sinkhorn | 8 | native | 0.0120663 | 0.676 | 1 |
| sinkhorn | 8 | julia | 0.0163094 | 0.914 | 1.35 |
| sinkhorn | 8 | ruvector | 0.178226 | 9.98 | 14.8 |
| sinkhorn | 128 | wasm | 0.523566 | 1 | 1.33 |
| sinkhorn | 128 | native | 0.394346 | 0.753 | 1 |
| sinkhorn | 128 | julia | 0.544264 | 1.04 | 1.38 |
| sinkhorn | 128 | ruvector | 21.6943 | 41.4 | 55 |
| sinkhorn | 2048 | wasm | 86.692 | 1 | 1.3 |
| sinkhorn | 2048 | native | 66.6827 | 0.769 | 1 |
| sinkhorn | 2048 | julia | 135.095 | 1.56 | 2.03 |
| sinkhorn | 2048 | ruvector | 4675.66 | 53.9 | 70.1 |
| bottleneck | 8 | wasm | 0.00228255 | 1 | 1.91 |
| bottleneck | 8 | native | 0.00119568 | 0.524 | 1 |
| bottleneck | 8 | hera | 0.108538 | 47.6 | 90.8 |
| bottleneck | 8 | julia | 0.0238039 | 10.4 | 19.9 |
| bottleneck | 128 | wasm | 0.0418069 | 1 | 2.07 |
| bottleneck | 128 | native | 0.02017 | 0.482 | 1 |
| bottleneck | 128 | hera | 6.42014 | 154 | 318 |
| bottleneck | 128 | julia | 7.49683 | 179 | 372 |
| bottleneck | 2048 | wasm | 17.4446 | 1 | 1.38 |
| bottleneck | 2048 | native | 12.6856 | 0.727 | 1 |
| bottleneck | 2048 | hera | 270.804 | 15.5 | 21.3 |
| bottleneck | 2048 | julia | excluded: worker exceeded call budget | — | — |
| wasserstein | 8 | wasm | 0.00335399 | 1 | 1.17 |
| wasserstein | 8 | native | 0.00286314 | 0.854 | 1 |
| wasserstein | 8 | hera | 0.204631 | 61 | 71.5 |
| wasserstein | 8 | julia | 0.00490601 | 1.46 | 1.71 |
| wasserstein | 128 | wasm | 0.149867 | 1 | 1.12 |
| wasserstein | 128 | native | 0.133945 | 0.894 | 1 |
| wasserstein | 128 | hera | 11.4682 | 76.5 | 85.6 |
| wasserstein | 128 | julia | 9.70646 | 64.8 | 72.5 |
| wasserstein | 2048 | wasm | 72.9358 | 1 | 1.14 |
| wasserstein | 2048 | native | 64.0607 | 0.878 | 1 |
| wasserstein | 2048 | hera | 796.972 | 10.9 | 12.4 |
| wasserstein | 2048 | julia | excluded: worker exceeded call budget | — | — |
| wasserstein1d | 8 | wasm | 0.000339305 | 1 | 1.67 |
| wasserstein1d | 8 | native | 0.000203302 | 0.599 | 1 |
| wasserstein1d | 4096 | wasm | 0.234829 | 1 | 1.26 |
| wasserstein1d | 4096 | native | 0.186038 | 0.792 | 1 |
| wasserstein1d | 1048576 | wasm | 124.939 | 1 | 0.901 |
| wasserstein1d | 1048576 | native | 138.599 | 1.11 | 1 |

Ratios = comparator / ours. Above one favors topolab. Native and wasm are distinct columns.

Build: `1c33a4cba65efe10de6a57d7c1f6a7bf8f430885`. Machine: Apple M2 Ultra, macOS-26.6.2-arm64-arm-64bit.

| Function | Size | wasm/native | Start load | Gate wait (s) | Overloaded |
|---|---:|---:|---:|---:|---|
| emd | 8 | 1.47 | 3.92 | 0.0 | False |
| emd | 128 | 0.273 | 4.00 | 0.0 | False |
| emd | 2048 | 1.02 | 4.00 | 0.0 | False |
| sinkhorn | 8 | 1.48 | 2.31 | 0.0 | False |
| sinkhorn | 128 | 1.33 | 2.52 | 0.0 | False |
| sinkhorn | 2048 | 1.3 | 2.40 | 0.0 | False |
| bottleneck | 8 | 1.91 | 3.56 | 0.0 | False |
| bottleneck | 128 | 2.07 | 3.51 | 0.0 | False |
| bottleneck | 2048 | 1.38 | 3.39 | 0.0 | False |
| wasserstein | 8 | 1.17 | 3.39 | 0.0 | False |
| wasserstein | 128 | 1.12 | 3.44 | 0.0 | False |
| wasserstein | 2048 | 1.14 | 3.24 | 0.0 | False |
| wasserstein1d | 8 | 1.67 | 2.29 | 0.0 | False |
| wasserstein1d | 4096 | 1.26 | 2.27 | 0.0 | False |
| wasserstein1d | 1048576 | 0.901 | 2.27 | 0.0 | False |

Checked losses against wasm: sinkhorn n=8: julia (0.914×).

See [README](README.md) for input scope, tolerances, timer boundaries, thread limitations and excluded exports. Causes of speed differences are unexplained. This is a sampled single-machine experiment, not a blanket package ranking.
