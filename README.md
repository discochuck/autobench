<img src="assets/icon.svg" width="64" height="64" alt="">

# autobench

Created in [T3 Code](https://t3.codes).

Autobench inventories local GitHub and Hugging Face provenance, polls upstreams,
and stores release candidates and benchmark attempts in SQLite.

## Inkling deployment handoff

Use the deployed 16 GiB configuration as the control when a new Inkling comparison is requested. Inkling 2 Mini Abliterated Aggressive `UD-Q4_K_XL` is deployed on demand with Maya v1.1.87 on port `18893`. The verified configuration uses a 16 GiB whole-GPU guard, a 131,072-token context allocation, a 4,096-token prefill chunk, and 32 staging slots. [Pinned launch configuration](inkling-abliterated-16g-20261201-031613/best-config.json)

Peak GPU memory was 15.41 GiB. At 3,616 input tokens, decode reached 70.5 tok/s and prefill reached 1,136.5 tok/s. The gateway returned an exact retrieval answer at 129,811 input tokens with prefill at 509.5 tok/s. The first startup exited before readiness. The retry and Pi file-read tool smoke test passed. [Full report](inkling-abliterated-16g-20261201-031613/REPORT.md) · [GPU receipt](inkling-abliterated-16g-20261201-031613/gateway-validation/gpu-receipt.json) · [Pi smoke test](inkling-abliterated-16g-20261201-031613/gateway-validation/pi-smoke.json)

## Benchmark prompt selection

Exclude French-language prompts and French-related tests from future benchmark runs. The Windows Inkling harness runs the Python task three times after its warmup. Historical traces retain the inputs used at the time.

## Benchmark infographics

Every worker attempt saves a shareable `benchmark.png` and its numeric receipt, `benchmark-metrics.json`, alongside `REPORT.md`. Rendering uses Python and `rsvg-convert` from librsvg and runs offline on CPU. The adapter may supply the numeric receipt itself. Otherwise the worker uses the GGUF sample ledger or the adapter's reported metrics. Timing tables give the input length, metric units and sample counts when the underlying probes recorded them. Audio and compatibility profiles retain their own measurements.

For a text performance comparison, use the supported 4K, 8K, 16K, 32K, 64K and 128K windows. Record actual prompt and output tokens, cold-cache status, decode after the first token, engine prefill, client TTFT and peak memory. Use the same prompts across configurations. Show repetitions, engine versions, quant and KV, draft mode, launch flags, weight pins and the hardware used. Report limited coverage and capacity failures explicitly. The Inkling runner includes this context sweep and a separate six-case compatibility screen. [Inkling commands and examples](inkling-engine-screen/README.md)

To rebuild a PNG from a numeric receipt or an existing worker attempt, run either command below.

```sh
python3 benchmark_card.py /path/to/benchmark-metrics.json
python3 benchmark_card.py /path/to/summary.json
```

## Local operation

Requires Python 3.11 or newer. Run these commands from the repository root.

```sh
python3 autobench.py inventory
python3 autobench.py poll
python3 autobench.py status [--state queued|failed|...] [--source SUBSTR] [--all]
python3 autobench.py show <job-id-prefix>
python3 autobench.py cancel <job-id-prefix...>
python3 autobench.py retry <job-id-prefix...>
python3 autobench.py enqueue <profile-substring>
python3 autobench.py validate
python3 autobench.py gc --prune-runs [--max-artifact-gb N] [--dry-run]
python3 autobench.py releases
python3 autobench.py profiles [--runnable]
python3 -m unittest -v
```

The inventory lives in `.autobench/inventory.json`. It distinguishes checkout
and download evidence from URLs mentioned in documents and lists unresolved
weight files. The watcher polls sources with checkout or download evidence
and sources matched by configured benchmark profiles. It checks publisher
catalogs daily. Hugging Face publisher discovery is limited to the 100 most
recently updated model repos per publisher. GitHub polls inspect the latest
five release entries, or the latest 30 tags for repos without releases. Use `[channels]` in the
configuration to specify `"github.com/owner/repo" = "tags"` for a repo.
Hugging Face polls compare supported weight and configuration files on the
default revision. Set standard `GH_TOKEN` and `HF_TOKEN` environment variables
if the sources need authentication. Poll errors are stored in
`.autobench/poll-errors.json` and in SQLite.

The user timer checks every 30 minutes and refreshes local inventory daily. The supplied units point at this
workspace. Change their working directory if the repo moves.

```sh
systemctl --user link "$PWD/systemd/autobench-watch.service" "$PWD/systemd/autobench-watch.timer"
systemctl --user enable --now autobench-watch.timer
journalctl --user -u autobench-watch.service
```

## Benchmark profiles

The local configuration enables Project Maya release compatibility screening
against the existing Maya-XS fixture. It builds the pinned source pair before
acquiring Labflow and runs baseline, candidate, and baseline again with the
same model, runtime settings, and arithmetic prompt. This stage checks that
both releases can load the checkpoint and produce the expected result.
Throughput qualification and hill-climbing require a longer workload. Other
model families and engines need their own adapters.

Run `python3 autobench.py profiles` to see the workload and prerequisites
for each source. An explicit `watch` registers a GitHub or Hugging Face repo
even before local download evidence exists. For Hugging Face, `branch` can
select a named revision such as an EXL3 quantization branch. Profiles without
a `command` collect release metadata and keep GPU jobs pending adapter setup.
LM Studio and npm entries describe their workloads and required feed adapters.

The text-GGUF profiles share `adapters/gguf-model.py`. The adapter verifies
and stages the selected weight and pinned baseline, then runs a single-user
12K-context ROCm screen with bracketing controls. It records decode, prefill,
TTFT, startup, sampled memory, and raw responses. Offload settings are fixed
within a comparison. This screen leaves qualification and hill-climbing pending.
VoxCPM2 and faster-whisper use `adapters/audio-model.py` for CPU screens with
pinned snapshots and fixed inputs. The adapter stages only declared model
files and saves generated waveforms or transcripts for quality review. The
other audio, MLX, EXL3, and original safetensors profiles still need compatible
runners and workload fixtures.

Engine profiles reuse the same screen with a fixed, checksum-verified local
GGUF. Stock llama.cpp and OpenSenseNova use an isolated ROCm candidate build.
Prism verifies the published ROCm archive digest and runs both release
archives in the same ROCm image. Maya retains its matched compatibility
check. Stock llama.cpp, Prism, and Maya resolve release tags directly over
Git, and OpenSenseNova follows its configured branch. These Git checks
continue when GitHub API requests are throttled.

For CPU-offloaded GGUFs, `screening_tier = "short"` keeps the 12K
allocation and uses 48 generated tokens per decode prompt plus 512- and
2,048-token prefill. The 32B and 70B profiles test additional GPU offload
and a smaller microbatch one change at a time. Use the full tier for 4K/8K
prefill and near-limit retrieval. Sweep results remain provisional.

The GGUF runner writes `probe-checkpoints.json` after each timing set.
An interrupted same-build baseline may reuse sets with matching files,
runtime, adapter, host and power fingerprints. Candidate comparisons and
sweeps use fresh brackets. The report includes the three baseline samples
and their spread. Recovery-blocked jobs are deferred until Labflow
clears its recovery marker. The local Labflow recovery command drains
benchmark containers labeled with that reservation before restoring the router.

A `serving = {clients = 2, context = 8192}` entry enables three concurrent
waves, each mixing a long prompt with short requests. Context is per slot.
Evidence includes TTFT percentiles, aggregate output rate, failures, and
inter-chunk latency. A stream chunk can contain multiple tokens, so the
native mean decode time per token is recorded separately.

GGUF quality checks use sandboxed Python repairs and exact retrieval
checks. The GLB coder also uses a network-isolated browser validator for
actual export and geometry checks. Visual grading remains manual. Whisper
reports word error rate against its reference transcript. VoxCPM2 uses
a fixed Whisper snapshot to screen intelligibility. These small fixed
workloads are checks for regressions.

To add a profile, add a table like the following.
Use actual baseline pins and a trusted adapter executable.

```toml
[[profiles]]
source = 'huggingface\.co/team/model-GGUF'
command = ['/absolute/path/to/adapter']
baseline = {revision = '0123456789abcdef0123456789abcdef01234567'}
model_file = 'model\.Q4_K_M\.gguf'
max_model_bytes = 10000000000
```

The optional GGUF stager requires a unique matching file, checks available
disk space, and verifies the downloaded bytes against the upstream SHA-256.
An engine profile supplies its own staging through its trusted adapter.

Run `python3 autobench.py work` to process one queued job. The worker passes
the job JSON path and attempt directory as the final two arguments. The
adapter is responsible for a matched baseline, candidate screening and
hill-climb, quality and stability gates, and recording the runtime image,
hardware, workloads, raw samples, and final settings. It writes
`result.json` into the attempt directory with a `verdict` of `improved`,
`regressed`, `inconclusive`, or `blocked`. Optional `metrics` map metric
names to `baseline`, `matched`, and `tuned` values. The worker records failures
and writes `REPORT.md` and `summary.json` alongside the raw log. An optional
`prepare` command receives the same arguments and runs before the reservation
for CPU-only staging or builds. The worker timer dispatches one job per tick
and skips the tick if another worker holds the lock.

```sh
systemctl --user link "$PWD/systemd/autobench-worker.service" "$PWD/systemd/autobench-worker.timer"
systemctl --user enable --now autobench-worker.timer
```

Deployment is reviewed through the existing Labflow workflow.

## Local benchmark wiki

Open `.autobench/wiki/index.html` in a browser. The wiki indexes worker
attempts, pilot runs, campaign reports, and standalone benchmark data in this
checkout. It also includes the model lab and its inference optimisation
archive under `~/models/amd-llm` when present. Reports and supporting files
stay in their original locations.

Run `python3 wiki/build.py` to rebuild the wiki immediately. The builder
uses `md2html` for Markdown tables and reports. To refresh automatically,
install the two wiki units from `systemd/` into
`~/.config/systemd/user/`, run `systemctl --user daemon-reload`, and enable
`autobench-wiki.timer` with `systemctl --user enable --now`. Refresh the
browser page to see newly indexed results.
