# autobench

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Dependencies: Zero](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen)

**Stop guessing whether the latest `llama.cpp`, Strata, or GGUF release is actually faster—or silently regressed at 32K–128K context.**
Autobench watches GitHub releases and Hugging Face repos, pins every candidate to a 40-char commit SHA and upstream SHA-256, runs matched baseline-vs-candidate A/B screens, and outputs shareable offline PNG infographics and JSON recipes.

![Sample Autobench Infographic](assets/sample-benchmark.png)

## Supported Engines & Backends

| Component | Supported Out of the Box |
| --- | --- |
| **Engines** | `llama.cpp`, `prismml-eng/llama.cpp`, `opensensenova/llama.cpp`, `Strata`, `RustingStrata`, `Project Maya`, plus any **OpenAI-compatible `/v1/chat/completions`** server (Ollama, vLLM, SGLang, LM Studio, `local-studio`) |
| **Backends** | `rocm`, `cuda`, `vulkan`, `metal` (`harness/backends.py`) |
| **Suites & Evals** | Declarative `suites/*.toml` (`speed-128k`, `coding-quick`, `niah`, `tool-calling`) + external eval bridge (`adapters/eval-bridge.py` for `lm-eval`, `evalplus`, `llama-eval.py`) |
| **Tracking Modes** | `release` (default), `minor`, `major`, `commits` |
| **GPU Execution** | Standalone (`use_labflow = false`) or queued via [Labflow](https://github.com/discochuck/labflow) with single- or multi-GPU (`--gpu`) support |

## Install

```sh
uv tool install git+https://github.com/discochuck/autobench.git
# or: pipx install git+https://github.com/discochuck/autobench.git
```

## Quickstart (60 seconds)

```sh
cp sources.example.toml sources.toml
python3 autobench.py --config sources.toml validate
python3 autobench.py profiles
python3 autobench.py status
```

Example `autobench compare` output:

```text
A: 2a80faf9 (improved)  vs  B: 17144183 (improved)

METRIC                                     JOB A           JOB B       DELTA
----------------------------------------------------------------------------
Decode 32K (tok/s)                          41.0            45.6      +11.2%
Decode 4K (tok/s)                           64.2            70.2       +9.4%
Prefill 4K (tok/s)                          1040            1136       +9.2%
TTFT 4K (s)                                 0.42            0.39       -7.1%
```

## Core Commands

```sh
python3 autobench.py poll
python3 autobench.py work [--gpu 0]
python3 autobench.py status [--state queued|failed|...] [--source SUBSTR] [--all]
python3 autobench.py show <job-id-prefix>
python3 autobench.py compare <job-a-prefix> <job-b-prefix>
python3 autobench.py export-recipe <job-id-prefix>
python3 autobench.py logs <job-id-prefix> [--tail 80] [-f]
python3 autobench.py cancel <job-id-prefix...>
python3 autobench.py retry <job-id-prefix...>
python3 autobench.py enqueue <profile-substring>
python3 autobench.py gc --prune-runs [--max-artifact-gb N] [--dry-run]
python3 autobench.py install-systemd [--dir ~/.config/systemd/user]
```

## Configuration (`sources.toml`)

See [sources.example.toml](sources.example.toml) for the full template. Set `[default_model]` once to define the GGUF tested across all engine profiles, and set `GH_TOKEN` / `HF_TOKEN` if your watched repos require auth.

## Infographics, Local Wiki & Contributing

- Every completed run writes `REPORT.md`, `summary.json`, `benchmark-metrics.json`, and `benchmark.png` (offline via `rsvg-convert`). Rebuild any card with `python3 benchmark_card.py /path/to/benchmark-metrics.json`.
- Build the static local wiki into `.autobench/wiki/index.html` with `python3 wiki/build.py`.
- Want to add a new engine or model source? See [CONTRIBUTING.md](CONTRIBUTING.md).

## Testing

The worker retries interrupted Labflow reservations under its own runs directory before dispatching the next job on that GPU. Failed recovery keeps dispatch deferred. The Docker memory probe exits when its reader disconnects or stops acknowledging samples for 30 seconds. Windows Ollama uses WDDM counters and a private Windows Job Object for each server tree. The adapter requires Windows PowerShell and `curl.exe` on WSL, or `curl` on native Linux.

Set `AUTOBENCH_TEST_DOCKER_IMAGE` to an existing local image with Python 3 to include the Docker client crash test. It runs with networking disabled and a simulated HIP driver. Set `AUTOBENCH_TEST_OLLAMA_EXE` to the WSL path of a staged Windows executable to test server ownership on an isolated loopback port.

```sh
python3 -m unittest -v
```

Licensed under [MIT](LICENSE).
