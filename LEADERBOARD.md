# Autobench Leaderboard

Aggregated from **13** completed hardware × model × engine runs.

## `Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S.gguf`

| Engine | Release | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ggml-org/llama.cpp` | `v1.1.1` | **inconclusive** | 36.6 | — | 1,122 | — | 21.88s | 13.05 GiB |
| `ggml-org/llama.cpp` | `baseline-4k-128k` | **inconclusive** | 33.3 | 31.6 | 1,089 | 610 | 41.85s | 15.14 GiB |

## `Inkling-2-Mini-SQ-10.strata`

| Engine | Release | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `niko1221/strata` | `baseline-4k-128k` | **inconclusive** | 124.8 | 90.5 | 2,257 | 824 | 7.31s | 15.42 GiB |
| `niko1221/strata` | `v0.2.29` | **regressed** | 126.2 | 88.7 | 2,379 | — | 6.42s | 15.16 GiB |

## `Offrail-27B-8G.gguf`

| Engine | Release | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `prismml-eng/llama.cpp` | `prism-b12232-f702476` | **improved** | 68.2 | — | 627 | — | 10.63s | 8.51 GiB |
| `prismml-eng/llama.cpp` | `baseline-4k-128k` | **inconclusive** | 33.2 | 40.0 | 589 | 267 | 24.57s | 11.07 GiB |
| `prismml-eng/llama.cpp` | `prism-b12303-ba8becb` | **regressed** | 35.9 | 39.8 | 627 | 447 | 25.60s | 10.86 GiB |

## `Qwen3.5-9B-Q4_K_M.gguf`

| Engine | Release | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ggml-org/llama.cpp` | `v1.1.1` | **improved** | 79.4 | 78.3 | 3,563 | 2,323 | 7.33s | 7.58 GiB |
| `prismml-eng/llama.cpp` | `prism-b12303-ba8becb` | **inconclusive** | 79.3 | 77.9 | 3,377 | 2,177 | 7.33s | 7.22 GiB |
| `prismml-eng/llama.cpp` | `prism-b12335-2a9effa` | **improved** | 79.8 | 77.8 | 3,381 | 2,181 | 7.34s | 7.57 GiB |
| `opensensenova/llama.cpp` | `master-9214bdb55454` | **inconclusive** | 75.7 | 74.9 | 3,459 | 2,052 | 6.33s | 7.40 GiB |
| `rustingstudio/rustingstrata` | `v1.7.0` | **regressed** | 87.7 | 64.1 | 2,781 | 898 | 1.26s | 7.55 GiB |
| `rustingstudio/rustingstrata` | `v1.8.0` | **regressed** | 79.2 | 60.3 | 2,801 | 899 | 1.25s | 7.77 GiB |
