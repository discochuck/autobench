# autobench

Zero-dependency (Python 3.11+ stdlib only) upstream release watcher, pinned GGUF/engine benchmark queue, and offline infographic generator.

![Sample Autobench Infographic](assets/sample-benchmark.png)

## Install

```sh
uv tool install git+https://github.com/<your-org>/autobench.git
# or: pipx install git+https://github.com/<your-org>/autobench.git
```

## Quickstart (60 seconds)

```sh
cp sources.example.toml sources.toml
python3 autobench.py validate
python3 autobench.py inventory
python3 autobench.py profiles
python3 autobench.py status
```

## Core Workflow

Autobench discovers local GitHub and Hugging Face provenance, polls upstreams for new releases/commits, pins every candidate to a 40-char commit SHA and upstream SHA-256, and dispatches matched baseline-vs-candidate benchmarks through [Labflow](https://github.com/labflow).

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

See [sources.example.toml](sources.example.toml) for a complete template. Key profile options:

- `watch`: GitHub (`github.com/owner/repo`) or Hugging Face (`huggingface.co/owner/repo`) source.
- `track`: `"release"` (default — every stable release), `"minor"` (major/minor bumps only), `"major"` (major bumps only), or `"commits"` (branch HEAD).
- `gpu`: Optional GPU slot/index forwarded to `labflow run --gpu <id>` and matched by `autobench.py work --gpu <id>`.
- `backend`: `"rocm"` (default), `"cuda"`, `"vulkan"`, or `"metal"` (see `harness/backends.py`).
- `use_labflow`: `"auto"` (default — uses `labflow` if on `PATH`, otherwise runs standalone), `true`, or `false`.
- `timeout_seconds` / `prepare_timeout_seconds`: Per-job execution and staging timeouts (defaults: 4h / 1h).
- `model_file` & `max_model_bytes`: Enables resumable HTTP Range GGUF staging with SHA-256 verification, local weight symlink deduplication, hash caching, and LRU garbage collection.

Set `GH_TOKEN` and/or `HF_TOKEN` if your watched repos require authentication.

## Benchmark Infographics & Local Wiki

Every completed attempt writes `REPORT.md`, `summary.json`, `benchmark-metrics.json`, and an offline SVG/PNG infographic (`benchmark.png`, via `rsvg-convert`). Rebuild any card standalone with:

```sh
python3 benchmark_card.py /path/to/benchmark-metrics.json
```

Build the static local wiki into `.autobench/wiki/index.html` with:

```sh
python3 wiki/build.py
```

## Testing

```sh
python3 -m unittest -v
```
