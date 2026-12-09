# Autobench Review Implementation Map

Mapping of every review item (W1–W10, #1–#20, and Parts 2–6) against commits on branch `t3/benchmark-methodology-review` (base `b1473f0`).

## Autobench Weaknesses (W1–W10)

| Item | Status | Commit(s) | Notes |
| --- | --- | --- | --- |
| **W1** (Unmatched arms / unverified effective config) | Fixed | `ea962f8` | Same Dockerfile recipe for baseline + candidate with cached baseline builds (`build-cache.json`), `CMakeCache.txt` + binary sha256, `harness/effective_config.py` parsing `/props` + startup logs, `verdict='blocked'` on config drift. |
| **W2** (Underpowered, multiplicity-blind verdict) | Fixed | `7df7c67`, `8af4a41` | Central `autobench_stats.py`: ABBA block design, A/A `NoiseRegistry` + `autobench calibrate`, TOST three-way verdicts, Holm–Bonferroni on secondary metrics, MDE on every row, exact MWU (≥4 launches/arm), hierarchical bootstrap (k≥5). Monte Carlo verified (FPR ≤ 5%, 6% power ≥ 80%). |
| **W3** (No contention detection on display GPU) | Fixed | `0a2205f` | `harness/contention.py`: WSL WDDM counter parser + persistent PowerShell sampler, Windows EventID 4101 TDR counter, Linux `/proc/*/fdinfo` + sysfs + `nvidia-smi`, GGUF KV preflight with display/headless reserve, per-arm invalidation & cross-arm drift warnings. |
| **W4** (Weak or fake quality gates) | Fixed | `c8b2dec`, `eaaffeb` | Deleted fake `{'passed': 1, 'scored': 1}` in Strata & RustingStrata; kept `*_stderr` in `eval-bridge.py`; deterministic prompts; `ignore_eos=True` speed probes; added `harness/quality.py` (llama-perplexity KLD + bundled `suites/kld-corpus.txt`, `n_probs=10` logprob diff, greedy first-divergence, NIAH matrix) and configurable `AUTOBENCH_GRADER_IMAGE`. |
| **W5** (llama.cpp watcher scope & silent 0-match) | Fixed | `e1cc1d2` | Kept semver default (`v1.x.y`), raised poll error on non-empty tag list with 0 matches, added opt-in `track = "builds"` (`b\d+`) and documented scope in `sources.example.toml`. |
| **W6** (Timeout path SIGKILLs Labflow & orphans GPU job) | Fixed | `3872955` | Replaced `subprocess.run(timeout=)` with `_run_managed()` (process group TERM → grace → KILL) and forwarded `--timeout` to Labflow with outer backstop buffer. |
| **W7** (Not standalone / not portable) | Fixed | `7b21d1b`, `43e52fb` | Added `harness/lease.py` (`LocalLease` + `autobench recover` + Labflow v1 protocol client); replaced all `LABFLOW_JOB` guards with `AUTOBENCH_LEASE`; removed hardcoded `/dev/dxg`, `19g`, `gfx1201`, `~/models/amd-llm`, `powercfg` crash off WSL, and Three.js prompts. |
| **W8** (Labflow auto-freeze bricks `adapters/`) | Fixed | `3872955` | `_build_freeze_contract()` passes stable job/model/adapter/harness/suite manifest via `--freeze-contract` without run-directory paths. |
| **W9** (`latest_only` cancels intermediate releases; no bisect) | Fixed | `7df7c67`, `03b404c` | Superseded jobs marked `skipped`; `plan_bisect_step()` auto-queues midpoint bisect on confirmed `slower` verdicts (skipped releases first, then commits, capped at `bisect_max_steps=8`). |
| **W10** (Broken wheel packaging, overclaimed README, regex compare) | Fixed | `dd8d08b`, `ef8b694`, `ef4a1b7` | Wheel ships `adapters/`, `harness/`, `suites/` (verified 45 files + `validate` from temp dir); XDG default paths; numeric `compare`; executable `suites/*.toml`; honest `README.md` with Context & Timing Method. |

## Roadmap Items (#1–#20 & Adoption Feature)

| # | Status | Repo & Commit(s) |
| --- | --- | --- |
| #1 | Fixed | AB `e1cc1d2` |
| #2 | Fixed | LF `5e64d64` |
| #3 | Fixed | LF `4d53950` |
| #4 | Fixed | LF `7d72304` |
| #5 | Fixed | LF `5b4a4c2` |
| #6 | Fixed | LF `e4cc144`, AB `3872955` |
| #7 | Fixed | LF `1c5b348`, AB `3872955` |
| #8 | Fixed | AB `ea962f8` |
| #9 | Fixed | AB `9c618bb` |
| #10 | Fixed | AB `c8b2dec` |
| #11 | Fixed | AB `ea962f8` |
| #12 | Fixed | AB `0a2205f`, LF `263dfef` |
| #13 | Fixed | AB `7df7c67`, AB `8af4a41` |
| #14 | Fixed | AB `eaaffeb` |
| #15 | Fixed | LF `3ae6af0`, AB `7b21d1b`, AB `43e52fb` |
| #16 | Fixed | LF `9a9dcd9` |
| #17 | Fixed | AB `dd8d08b` |
| #18 | Fixed | AB `7df7c67`, AB `03b404c` |
| #19 | Fixed | LF `9a9dcd9` |
| #20 | Fixed | LF `9a9dcd9`, AB `ef8b694`, AB `ef4a1b7` |
| Adoption (`autobench ab`) | Fixed | AB `03b404c` |

## Items to Port to Live `~/.t3/projects/autobench` (`master` `3d91e88`)

Your live install was intentionally NOT modified. When you are ready to port these fixes to `master`:
1. **Must port (safety & correctness):** `3872955` (pgid timeouts + `--freeze-contract`), `7b21d1b` + `43e52fb` (Labflow v1 lease protocol & `AUTOBENCH_LEASE`), `ea962f8` (matched build recipe + effective config check), `7df7c67` + `8af4a41` (central stats engine, noise registry, symmetric arms, per-length TTFT/ITL/decode-at-depth), `0a2205f` (WSL WDDM/TDR contention telemetry).
2. **Revert two live-only regressions on `master`:**
   - `adapters/benchmark_workloads.py`: `master` currently marks a run `improved` even when both arms fail quality; restore the quality parity guard or route through `autobench_stats.evaluate_samples`.
   - `harness/rocm_gguf.py`: `master` falls back to `self.samples[-1:]` when a phase has zero memory samples, hiding missing telemetry; raise or flag missing phase telemetry instead.
3. **Preserve on `master` when porting:** your `adapters/ollama-engine.py` (404 lines — wire it to `AUTOBENCH_LEASE` and `autobench_stats`), your `ik_llama.cpp` build flags (add via profile `cmake_flags` instead of hardcoding `gfx1201`), and your local `sources.toml` (`AUTOBENCH_ROUTER_CONTAINER` can stay in your local env/profile).

## Real-Hardware Verification Commands (Run Manually on Your Workstation)

Do not run these inside CI or unattended agents while your daily-driver server is serving live traffic:

```sh
# 1. Verify WSL environment fingerprint + WDDM counter + TDR parsing on real Windows interop
python3 -c "import json; from harness.environment import collect_environment; print(json.dumps(collect_environment(), indent=2))"
python3 -c "from harness.contention import count_tdr_events, WslContentionSampler; import time; s=WslContentionSampler(); s.start(); time.sleep(5); rows=s.stop(); print('TDRs:', count_tdr_events(), 'samples:', len(rows), rows[-1] if rows else None)"

# 2. Populate A/A noise registry on your actual hardware/model
autobench calibrate llama.cpp --blocks 2
autobench work

# 3. Verify llama-perplexity KLD check against two real engine images (replace paths/images)
python3 -c "from harness.quality import run_kld_check; print(run_kld_check(['docker','run','--rm','<BASE_IMG>','/app/llama-perplexity','-m','/weights/model.gguf'], ['docker','run','--rm','<CAND_IMG>','/app/llama-perplexity','-m','/weights/model.gguf'], 'suites/kld-corpus.txt', '/tmp/kld-check'))"

# 4. Standalone A/B smoke test (replace SHAs and model path)
autobench ab <OLD_40_CHAR_SHA> <NEW_40_CHAR_SHA> --model /path/to/model.gguf --suite speed-128k --pause-server
```
