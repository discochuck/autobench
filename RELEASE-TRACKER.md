# Personal inference release tracker

Answer one question first. Should I replace my installed llama.cpp build on my RX 9070 XT for the model and context lengths I actually use?

Build this inside Autobench as a local, read-only feature. Labflow contributes queue and restoration evidence when present. Keep the first milestone usable with no network, GPU, Docker or Labflow. Installation and baseline changes always require an explicit user action.

## 1. Index existing attempts

Start with one named profile, one GGUF hash, one backend and an explicitly selected installed commit. Proposed command `autobench tracker build --profile daily` writes a local index and a self-contained HTML page.

- Join the existing jobs database with each worker attempt under `runs/` and standalone attempt under `ab/`. Accept extra directories for custom outputs. Read recipe, summary, result and artifact links. Keep failed attempts even when recipes are absent.
- Identify attempts by source, job ID and attempt directory. Store content hashes for refresh. Preserve reruns and exclude duplicates. Keep imported paths local and escape all labels. Skip malformed records with visible reasons.
- Group direct engine comparisons by baseline commit and binary hash, model SHA-256, hardware, OS and driver, backend, build settings, effective inference settings, prompt set, allocated context, measured length, decode budget and timing source. Mark missing identity as unverified. Separate model changes, driver changes and incompatible runs. Never infer a direct comparison from unrelated historical numbers.

Acceptance test — import a valid pair twice, a failed retry, a changed model, an uncalibrated run and an unrelated driver update. Rebuilding produces identical counts. Only the valid pair contributes to the upgrade decision.

## 2. Show the decision and evidence

Show installed and candidate revisions, date, decision, main reason and the next action. Keep the last valid result visible alongside any newer failure. Link each attempt to its report, recipe, cards, receipts and logs.

| Decision | Rule, evaluated in order |
| --- | --- |
| Blocked | Recovery pending, failed restore or insufficient VRAM. Resolve safety first. |
| Retest | Missing or mismatched evidence, invalid contention, stale calibration, an inconclusive result or a missing required length. |
| Hold | Confirmed quality failure, meaningful regression at any required length, or no practical improvement. |
| Check quality | Speed improved and the required quality checks are missing. |
| Upgrade candidate | A calibrated improvement on the chosen primary metric passes all required quality, latency and memory checks. |

Default proposal — prioritize decode at the user's most frequent measured input length. Require a second matched run to confirm an upgrade. Use the recorded statistical verdicts and thresholds. If per-length evidence cannot support a decision, request a retest. Never turn a missing cell into zero.

The overview shows a release timeline and the reason for each decision. Detail tables use populated lengths as rows and engine configurations as columns. Display allocated context separately. Show launch counts, repeat counts, variance, confidence intervals, minimum detectable effect, VRAM headroom and contention. Keep prefill, decode and TTFT separate. Suppress absolute local paths and host identifiers in shared exports.

## 3. Qualify the first profile on hardware

1. On the WSL display GPU, verify adapter identity, free memory and reserve against the host. Start with a short workload that fits. Confirm an active server blocks standalone execution.
2. In a maintenance window, run same-build calibration and a known two-build comparison. Repeat the pair. Expand to 32K, 64K and the largest safe populated length only when memory permits. Record skipped lengths and reasons.
3. Run the same profile through Labflow. Check actual stop, released memory, child cleanup, restored model and a successful completion. Exercise cancellation with a disposable router first. Compare the decisions with standalone results.
4. Save the overview, separate metric cards, numeric receipts and linked report for each run. Qualify native Linux, Windows and macOS separately before claiming equivalent support.

## 4. Add monitoring after the first decision works

Reuse polling and queue commands for opt-in checks with a daily time budget. Pin the installed baseline until explicitly promoted. Keep a separate fixed reference for long-term drift. Feed only comparable direct ratios into `harness/history.py` and reset the series on environment changes. Show A/A noise drift separately from release drift. Test missing releases, re-anchoring and gradual degradation before enabling alerts.

Defer automatic installation, a hosted dashboard, public rankings, remote scheduling and additional engine families until this flow reliably answers the first question.
