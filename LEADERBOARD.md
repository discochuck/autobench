# Autobench Leaderboard

Aggregated from **30** completed hardware × model × engine runs (descriptive view unless scoped by `ranked_experiment_id`).

## `Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S.gguf`

| Engine | Release | Ctx | KV | ABI | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `ggml-org/llama.cpp` | `v1.1.1` | — | `—` | `unknown` | **inconclusive** | 36.6 | — | 1,122 | — | 21.88s | 13.05 GiB |
| `ggml-org/llama.cpp` | `baseline-4k-128k` | 128K | `—` | `unknown` | **inconclusive** | 33.3 | 31.6 | 1,089 | 610 | 41.85s | 15.14 GiB |

## `Inkling-2-Mini-SQ-10.strata`

| Engine | Release | Ctx | KV | ABI | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `niko1221/strata` | `baseline-4k-128k` | 128K | `—` | `unknown` | **inconclusive** | 124.8 | 90.5 | 2,257 | 824 | 7.31s | 15.42 GiB |
| `niko1221/strata` | `v0.2.31` | 64K | `—` | `unknown` | **inconclusive** | 126.0 | 88.8 | 2,381 | — | 5.73s | 15.60 GiB |
| `niko1221/strata` | `v0.2.33` | 64K | `—` | `unknown` | **inconclusive** | 125.4 | 88.4 | 2,376 | — | 6.68s | 15.31 GiB |
| `niko1221/strata` | `v0.2.29` | 64K | `—` | `unknown` | **regressed** | 125.0 | 88.1 | 2,369 | — | 8.15s | 15.49 GiB |

## `Inkling-2-Mini-UD-Q2_K_XL.gguf`

| Engine | Release | Ctx | KV | ABI | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `ggml-org/llama.cpp` | `calibrate-0c602eb6-1797825238` | 36K | `f16` | `linux-wsl2-rocm` | **inconclusive** | 72.8 | 68.4 | 390 | — | 61.22s | 11.16 GiB |

## `Offrail-27B-8G.gguf`

| Engine | Release | Ctx | KV | ABI | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `prismml-eng/llama.cpp` | `prism-b12232-f702476` | — | `—` | `unknown` | **improved** | 68.2 | — | 627 | — | 10.63s | 8.51 GiB |
| `prismml-eng/llama.cpp` | `baseline-4k-128k` | 128K | `—` | `unknown` | **inconclusive** | 33.2 | 40.0 | 589 | 267 | 24.57s | 11.07 GiB |
| `prismml-eng/llama.cpp` | `prism-b12303-ba8becb` | 128K | `—` | `unknown` | **regressed** | 35.9 | 39.8 | 627 | 447 | 25.60s | 10.86 GiB |

## `Qwen3.5-9B-Q4_K_M.gguf`

| Engine | Release | Ctx | KV | ABI | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |
|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `ollama/ollama` | `v0.40.23` | 128K | `—` | `wsl` | **regressed** | 100.2 | 95.8 | 3,787 | 2,400 | 1.96s | 7.87 GiB |
| `ollama/ollama` | `v0.40.22` | 128K | `—` | `unknown` | **inconclusive** | 97.9 | 93.2 | 4,057 | 2,497 | 3.49s | 8.46 GiB |
| `ggml-org/llama.cpp` | `v1.2.0` | 128K | `—` | `unknown` | **regressed** | 84.1 | 90.1 | 3,354 | 2,234 | 5.29s | 8.25 GiB |
| `ggml-org/llama.cpp` | `calibrate-b1b770d9-1797822897` | 36K | `f16` | `linux-wsl2-rocm` | **inconclusive** | 82.8 | 81.2 | 3,506 | — | 6.33s | 7.31 GiB |
| `ggml-org/llama.cpp` | `calibrate-b1b770d9-1797823353` | 128K | `f16` | `linux-wsl2-rocm` | **inconclusive** | 82.7 | 81.2 | 3,474 | 2,118 | 7.85s | 10.24 GiB |
| `ggml-org/llama.cpp` | `v1.1.1` | 128K | `—` | `unknown` | **improved** | 79.9 | 79.4 | 3,583 | 2,324 | 7.32s | 7.12 GiB |
| `prismml-eng/llama.cpp` | `prism-b12303-ba8becb` | 128K | `—` | `unknown` | **inconclusive** | 79.3 | 77.9 | 3,377 | 2,177 | 7.33s | 7.22 GiB |
| `prismml-eng/llama.cpp` | `prism-b12335-2a9effa` | 128K | `—` | `unknown` | **improved** | 79.8 | 77.9 | 3,385 | 2,181 | 7.30s | 7.12 GiB |
| `prismml-eng/llama.cpp` | `prism-b12368-cefef7c` | 128K | `—` | `unknown` | **improved** | 78.9 | 77.7 | 3,380 | 2,176 | 6.30s | 7.59 GiB |
| `opensensenova/llama.cpp` | `master-9214bdb55454` | 128K | `—` | `unknown` | **inconclusive** | 75.4 | 74.5 | 3,496 | 2,054 | 6.31s | 7.12 GiB |
| `rustingstudio/rustingstrata` | `v1.7.0` | 128K | `—` | `unknown` | **regressed** | 87.7 | 64.1 | 2,781 | 898 | 1.26s | 7.55 GiB |
| `rustingstudio/rustingstrata` | `v1.8.0` | 128K | `—` | `unknown` | **regressed** | 79.2 | 60.3 | 2,801 | 899 | 1.25s | 7.77 GiB |
| `rustingstudio/rustingstrata` | `v1.8.4` | 128K | `—` | `unknown` | **regressed** | 79.0 | 59.5 | 2,754 | 920 | 1.24s | 8.61 GiB |
| `rustingstudio/rustingstrata` | `v1.8.3` | 128K | `—` | `unknown` | **regressed** | 80.0 | 59.2 | 2,783 | 920 | 1.25s | 8.62 GiB |
| `rustingstudio/rustingstrata` | `v1.8.1` | 128K | `—` | `unknown` | **regressed** | 78.5 | 59.2 | 2,774 | 899 | 1.24s | 7.32 GiB |
| `rustingstudio/rustingstrata` | `v1.8.2` | 128K | `—` | `unknown` | **regressed** | 79.2 | 58.7 | 2,776 | 898 | 1.30s | 7.49 GiB |
| `rustingstudio/rustingstrata` | `v1.8.5` | 128K | `—` | `unknown` | **regressed** | 79.3 | 58.2 | 2,696 | 896 | 1.24s | 8.76 GiB |
| `rustingstudio/rustingstrata` | `v1.8.6` | 128K | `—` | `wsl` | **inconclusive** | 79.8 | 54.0 | 2,775 | 920 | 1.25s | 8.01 GiB |
| `ikawrakow/ik_llama.cpp` | `main-6b7f59784e9c` | 36K | `—` | `unknown` | **regressed** | — | 52.4 | 874 | — | 7.26s | 6.86 GiB |
| `ikawrakow/ik_llama.cpp` | `main-6a5d03ca8e7d` | 36K | `—` | `unknown` | **regressed** | — | 52.0 | 893 | — | 7.27s | 6.42 GiB |
