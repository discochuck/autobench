# autobench

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Dependencies: Zero](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen)

**Stop guessing whether the latest `llama.cpp`, Strata, or GGUF release is actually faster or silently regressed at 32K–128K context.**
Autobench watches GitHub releases and Hugging Face repos, builds matched baseline-vs-candidate arms, checks effective server configs and GPU contention, runs calibrated ABBA statistical screens, and renders verdict-first Markdown, SVG, HTML, PNG, and canonical JSON recipes.

![Sample Autobench Infographic](assets/sample-benchmark.png)

## Supported Engines, Backends & Execution Modes

| Component | Supported Out of the Box |
| --- | --- |
| **Platforms** | **Linux**, **WSL2**, **macOS** (Apple Silicon Metal), and **Windows** (native CUDA/Vulkan/HIP or Docker) — pure Python 3.11+ stdlib |
| **Engines** | `llama.cpp` (Docker or **Docker-free native** `adapters/native-llama.py`), `prismml-eng/llama.cpp`, `opensensenova/llama.cpp`, `ikawrakow/ik_llama.cpp`, `Strata`, `RustingStrata`, `Project Maya`, plus OpenAI-compatible `/v1/chat/completions` endpoints (`adapters/openai-http.py`) |
| **Backends** | `rocm` (Linux & WSL2), `cuda` (Linux & Windows), `vulkan` (Linux & Windows), `metal` (macOS native) |
| **Suites & Evals** | Executable declarative `suites/*.toml` (`speed-128k`, `coding-quick`, `niah`, `tool-calling`), KLD corpus (`suites/kld-corpus.txt`), and `adapters/eval-bridge.py` (`lm-eval`, `evalplus`) |
| **Tracking Modes** | `release` (default: semver `v1.x.y`), `builds` (opt-in `bNNNN` tags), `minor`, `major`, `commits` |
| **GPU Lease Model** | **Standalone (`LocalLease`)** with flock, VRAM preflight, daily-driver detection, optional `--pause-server` + `autobench recover`; or **optional [Labflow](https://github.com/discochuck/labflow)** via protocol v1 (`labflow version --json`) with graceful fallback to local mode |

## Install

```sh
uv tool install git+https://github.com/discochuck/autobench.git
# or: pipx install git+https://github.com/discochuck/autobench.git
```

When installed as a package, Autobench defaults to XDG paths (`~/.config/autobench/sources.toml`, `~/.local/state/autobench`). Inside a git checkout, it defaults to `./sources.toml` and `./.autobench`.

## Quickstart

```sh
# Docker-free native A/B on macOS (Metal), Windows (llama-server.exe), Linux, or WSL:
autobench ab <old-ref> <new-ref> --model /path/to/model.gguf \
  --baseline-bin /path/to/old/llama-server --candidate-bin /path/to/new/llama-server

# Watcher / queue workflow:
cp sources.example.toml sources.toml
autobench --config sources.toml validate
autobench profiles
autobench calibrate llama.cpp --blocks 2
```

## Context and Timing Method

1. **Allocated vs populated context:** Every run pins `--ctx-size` (allocated window, e.g. 131,072) and measures exact populated prompt lengths verified from server `prompt_n` with `cache_prompt = false` and `cache_n == 0`. Both numbers are reported on every chart and table.
2. **Server vs client timings:** Prefill (`prompt_per_second`) and decode (`predicted_per_second`) come from engine timings with `ignore_eos = true` and fixed `n_predict` (default 128 tokens at depth). Client wall clock measures per-length `TTFT_L` (first streamed token) and inter-token latency (`itl_p50_s`, `itl_p95_s`).
3. **Replication and warmup:** The unit of replication is a **server launch**, arranged in counterbalanced **ABBA blocks** (`k = 2` screen, auto-escalating up to `k = 6` when inconclusive). Every length gets 1 discarded warmup probe, then `r = 3` repeats up to 32K and `r = 2` at 64K–128K.
4. **Statistical verdict & MDE:** Launch medians are paired per block as log-ratios. Launch noise `sigma` comes from the per-(host, engine, model, metric, length) A/A noise registry (`autobench calibrate`), inflated by `max(1, sigma_run / sigma_registry)`. Without a fresh registry entry, verdicts cap at `inconclusive (uncalibrated)`. Three-way TOST verdicts (`faster`, `slower`, `no_change`, `inconclusive`, `invalid`, `blocked`) use `alpha = 0.05`, `power = 0.80`, practical thresholds (`decode/prefill = 3%`, `ttft = 5%`, `vram = max(1%, 128 MiB)`), Holm–Bonferroni on secondary metrics, and always publish the **Minimum Detectable Effect (MDE)**.
5. **Single-GPU display contention:** Preflight enforces `free_vram >= model + KV(ctx) + reserve` (`max(1.5 GiB, 1.5 * foreign_peak)` on display GPUs, `512 MiB` headless). Arms are invalidated on any Windows TDR EventID 4101, WDDM shared-memory demotion > 64 MiB, foreign 3D utilization p95 > 5%, power-plan change, or within-arm sentinel drift > 2 sigma.

## Core Commands

```sh
autobench ab <old-ref> <new-ref> --model PATH.gguf [--suite speed-128k]
autobench calibrate <profile> [--blocks 2]
autobench poll
autobench work [--gpu 0] [--pause-server]
autobench recover
autobench status [--state queued|faster|slower|no_change|skipped|...] [--source SUBSTR] [--all]
autobench show <job-id-prefix>
autobench compare <job-a-prefix> <job-b-prefix>
autobench export-recipe <job-id-prefix>
autobench logs <job-id-prefix> [--tail 80] [-f]
autobench cancel / retry / enqueue / gc / validate / install-systemd
```

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `GH_TOKEN` / `HF_TOKEN` | Optional GitHub / Hugging Face API auth for polling and gated downloads (stripped from benchmark child env) |
| `HF_HUB_CACHE` | Override Hugging Face local cache path for `inventory` |
| `XDG_CONFIG_HOME` / `XDG_STATE_HOME` | Override default config/state roots when installed outside a checkout |
| `AUTOBENCH_LEASE` | Set automatically by Autobench (`local` or `labflow`) for adapter lease verification |
| `AUTOBENCH_RUN_ID` | Set automatically per attempt for Docker container labeling (`autobench.run=...`) |
| `AUTOBENCH_ROUTER_CONTAINER` | Optional Docker container name of a local daily-driver inference server |
| `AUTOBENCH_GRADER_IMAGE` | Optional Docker image ID/ref used by Python repair quality tests (marks `unavailable` if unset) |
| `AUTOBENCH_BUILD_CACHE` | Optional path to baseline Docker build cache JSON |
| `AUTOBENCH_OPENAI_ENDPOINT` / `AUTOBENCH_OPENAI_MODEL` / `AUTOBENCH_OPENAI_API_KEY` | Endpoint settings for `adapters/openai-http.py` and `adapters/eval-bridge.py` |

## Artifacts & Reporting

Every run writes:
- `recipe.json` (canonical Part-5 JSON, schema v2 — source of truth)
- `VERDICT.md` + `verdict.svg` (paste-ready GitHub issue/PR verdict with CIs, MDE, environment, and contention)
- `report.html` (single-file zero-JS, zero-CDN interactive drill-down)
- `benchmark.svg`, `benchmark-metrics.json`, and `benchmark.png` (PNG via `rsvg-convert` when installed; SVG is always generated using stdlib)

## Testing

```sh
python3 -m unittest -v
```

Licensed under [MIT](LICENSE).
