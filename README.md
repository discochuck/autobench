# autobench

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Dependencies: Zero](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen)

**Stop guessing whether the latest `llama.cpp`, Strata, or GGUF release is actually faster or silently regressed at 32K–128K context.**
Autobench watches GitHub releases and Hugging Face repos, builds matched baseline-vs-candidate arms, checks effective server configs and GPU contention, runs calibrated ABBA statistical screens, and renders verdict-first Markdown, SVG, HTML, PNG, and canonical JSON recipes.

![Sample Autobench Infographic](assets/sample-benchmark.png)

## Supported Engines, Backends & Execution Modes

| Component | Target configurations and integrations |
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

## Standalone release checks

Use two trusted Git refs. Source builds require Git, CMake, a C++ compiler and the selected backend SDK. Autobench checks out the resolved commits, builds the same target with common flags and checks each executable's reported commit and SHA-256 before measuring. To skip builds, provide both binary paths as above. Full 40-character refs allow offline identification. Prebuilt flags remain unverified. Each attempt needs a fresh output directory.

```sh
autobench ab OLD OLD --model model.gguf --backend rocm --blocks 4
autobench ab OLD NEW --model model.gguf --backend rocm --blocks 4
```

Replace OLD and NEW with your refs. Run the same-build A/A first to record launch noise in the same state directory. Use an explicit backend when auto-detection is ambiguous, particularly on WSL. A speed screen alone leaves output quality unknown.

## Context and Timing Method

1. The native speed-128k suite allocates 131072 tokens and measures 4096 through 130048 populated tokens. Each input gets a discarded warmup and three repeats with 64 generated tokens. The server must confirm prompt length, zero cached tokens and complete decode. Other adapters can have shorter panels. Compare measured lengths and keep gaps visible.
2. Prefill and decode throughput come from server timings. TTFT and streaming intervals use the client clock. A server launch is the replication unit. Two paired blocks give ABBA with the default seed. Use `--blocks 4` or `--blocks 6` for more evidence. Repeats within a launch contribute to its median.
3. A/A and A/B use the same verdict path. Missing calibration limits performance conclusions. Review effective configuration, confidence intervals, minimum detectable effect, quality evidence and contention before upgrading.
4. On the primary display GPU, native preflight estimates weights plus KV and reserve where memory counters are available. Pass `--need-vram-mib N` to require a verified minimum plus display reserve. Missing automatic telemetry produces a warning. Available signals vary by OS. Windows and WSL use dedicated memory counters, with the largest dedicated adapter first. Shared memory, resets, competing graphics use and sentinel drift can invalidate a run when measured. No probe guarantees protection from a driver reset.
5. Standalone mode refuses a detected active server. For a compatible Docker router set `AUTOBENCH_ROUTER_CONTAINER`, optionally `AUTOBENCH_ROUTER_URL` (default http://127.0.0.1:8080) and `AUTOBENCH_ROUTER_MODEL`, then use `--pause-server`. Restore verifies health and a completion. Run `autobench recover` after interruption using the same state and router settings. With `--use-labflow`, configure the router or service hooks in Labflow first. Use one queue or shared state directory per GPU.

## Personal release tracker

Build a private, offline dashboard from the current state directory. The tracker runs without a GPU, network, sources.toml or Labflow. It reads the jobs and observed releases tables, worker attempts under `runs/`, and standalone comparisons under `ab/`. An optional import can be another state directory, a parent of custom attempts or an individual attempt directory.

```sh
autobench tracker build --profile daily
autobench tracker build --profile daily --import /path/to/another/.autobench
```

Open the printed `index.html` locally with JavaScript enabled. Search by source, release label or commit. Expand **Observed releases** to find gaps. Select a day to filter the run history, then select an attempt for evidence. The bars count attempts on active UTC days, including retries. Job state is the latest queue state and may differ from an older attempt's verdict.

Optionally supply `--labflow-state PATH` to remember a Labflow state directory and block recommendations while any GPU has pending recovery. Each named profile remembers imports and the selected baseline under `STATE/tracker/PROFILE/`. Rebuild to refresh. The HTML and JSON contain local links and run details. Keep them private. The original linked artifacts must stay in place.

### Enable recommendations

Identify the commit you actually run. Use a trusted source build for the baseline, then run an A/A calibration and two A/B comparisons with the same settings. Choose a suite that fits your GPU. The example uses the default speed-128k suite.

```sh
autobench ab OLD OLD --model model.gguf --blocks 4
autobench ab OLD NEW --model model.gguf --blocks 4 --check-output
autobench ab OLD NEW --model model.gguf --blocks 4 --check-output
autobench tracker build --profile daily --pin /path/to/first/comparison/recipe.json --primary 32768
```

Pinning selects the **baseline** of an imported recipe and its environment. The default primary length is the most frequently measured decode length for that profile, with ties resolved in suite order. All configured populated lengths must have usable prefill, decode and TTFT evidence. Repin explicitly after changing installations, models or drivers. Use another profile to retain a separate reference.

The native `--check-output` option compares hashes of generated text across repeats and launches. An unstable baseline leaves quality unknown. An exact match establishes parity on the tested prompts only. A difference warrants inspection and can reflect harmless numerical variation. The screen does not assess correctness on other tasks.

- **Blocked** indicates memory or recovery problems.
- **Retest** covers unverified identity, missing evidence, contention, uncertain measurements or a pending confirmation.
- **Hold** indicates a regression, failed check or insufficient primary gain.
- **Check quality** indicates a speed gain with missing quality evidence.
- **Upgrade candidate** requires two distinct passing comparisons of the same build against the pinned installation. Installation remains manual.

Historical attempts without matched build flags, prompt hashes or statistical evidence stay visible. After three comparable releases, the dashboard shows a decode drift signal against the pinned reference. Same-build drift is tracked separately. Both signals are diagnostic. For opt-in monitoring, run the existing `autobench poll` and `autobench work` workflow separately, then rebuild the tracker. Building the dashboard never schedules jobs or changes servers.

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

Completed comparisons produce the following artifacts. Install `rsvg-convert` for PNG export. A renderer error is recorded alongside any available SVG and numeric receipt. Failed standalone attempts keep a summary and report with available logs.
- `recipe.json` (canonical Part-5 JSON, schema v2 — source of truth)
- `VERDICT.md` + `verdict.svg` (paste-ready GitHub issue/PR verdict with CIs, MDE, environment, and contention)
- `report.html` (single-file zero-JS, zero-CDN interactive drill-down)
- `benchmark.svg`, `benchmark-metrics.json`, and `benchmark.png` (PNG via `rsvg-convert` when installed; SVG is always generated using stdlib)

## Testing

The worker retries interrupted Labflow reservations under its own runs directory before dispatching the next job on that GPU. Failed recovery keeps dispatch deferred. The Docker memory probe exits when its reader disconnects or stops acknowledging samples for 30 seconds. Windows Ollama uses WDDM counters and a private Windows Job Object for each server tree. The adapter requires Windows PowerShell and `curl.exe` on WSL, or `curl` on native Linux.

Set `AUTOBENCH_TEST_DOCKER_IMAGE` to an existing local image with Python 3 to include the Docker client crash test. It runs with networking disabled and a simulated HIP driver. Set `AUTOBENCH_TEST_OLLAMA_EXE` to the WSL path of a staged Windows executable to test server ownership on an isolated loopback port.

```sh
python3 -m unittest -v
```

Licensed under [MIT](LICENSE).
