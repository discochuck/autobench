#!/usr/bin/env python3
"""Build and publish the Autobench Portfolio page to Canvi.

Generates a self-contained HTML portfolio matching the Canvi editorial design
(https://discobox-1.tail3fb36c.ts.net:8443/a/hwkzfdmbsf3g) from local Autobench
state (.autobench/state.sqlite + runs/*/*) and publishes versioned updates via
the Canvi HTTP API over Tailscale.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import socket
import sqlite3
import subprocess
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / ".autobench"
DB_PATH = STATE_DIR / "state.sqlite"
RUNS_DIR = STATE_DIR / "runs"
CANVI_STATE_PATH = STATE_DIR / "canvi.json"
DEFAULT_CANVI_URL = "https://discobox-1.tail3fb36c.ts.net:8443"

BANDS = ["4K", "8K", "16K", "32K", "64K", "128K"]
MODEL_SHORT = {
    "Qwen3.5-9B-Q4_K_M.gguf": "Qwen3.5 9B · Q4_K_M",
    "Inkling-2-Mini-SQ-10.strata": "Inkling 2 Mini · SQ-10",
    "Offrail-27B-8G.gguf": "Offrail 27B · 8G",
    "Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S.gguf": "Qwen3.8 27B · IQ3_S",
}
ENGINE_SHORT = {
    "ggml-org/llama.cpp": "llama.cpp",
    "prismml-eng/llama.cpp": "PrismML llama.cpp",
    "opensensenova/llama.cpp": "OpenSenseNova",
    "ikawrakow/ik_llama.cpp": "ik_llama.cpp",
    "rustingstudio/rustingstrata": "RustingStrata",
    "niko1221/strata": "Strata",
    "ollama/ollama": "Ollama",
    "mw00/project-maya": "Project Maya",
}


def short_source(src: str) -> str:
    return src.removeprefix("huggingface.co/").removeprefix("github.com/")


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short=12", "HEAD"], text=True).strip()
    except Exception:
        return "local"


def token_to_band(toks: int) -> str:
    if toks < 2000:
        return "short"
    if toks <= 5500:
        return "4K"
    if toks <= 11000:
        return "8K"
    if toks <= 22000:
        return "16K"
    if toks <= 45000:
        return "32K"
    if toks <= 90000:
        return "64K"
    return "128K"


def parse_tuned_metrics(run_dir: Path) -> dict[str, float]:
    """Extract 'New tuned' metrics from result.json if tuning_sweep accepted a trial."""
    rj = run_dir / "result.json"
    if not rj.exists():
        return {}
    try:
        data = json.loads(rj.read_text(errors="replace"))
    except Exception:
        return {}
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        return {}
    tuned: dict[str, float] = {}
    for name, vals in metrics.items():
        if isinstance(vals, dict) and vals.get("tuned") is not None:
            try:
                tuned[name] = float(vals["tuned"])
            except (TypeError, ValueError):
                pass
    return tuned


def extract_error_line(run_dir: Path | None, summary: dict[str, Any] | None) -> str:
    if run_dir and (run_dir / "worker.log").exists():
        lines = [l.strip() for l in (run_dir / "worker.log").read_text(errors="replace").splitlines() if l.strip()]
        for ln in reversed(lines[-40:]):
            if re.search(r"(Error|Exception|TimeoutError|FileNotFoundError|RuntimeError|HTTPError|KeyboardInterrupt|nonfinite|failed)", ln):
                return ln[:220]
    if summary:
        err = (summary.get("result") or {}).get("reason") or summary.get("error") or ""
        return " ".join(str(err).split())[:220]
    return ""


def parse_measurements_from_bm(bm_path: Path, tuned: dict[str, float]) -> tuple[list[dict[str, Any]], float | None, float | None]:
    """Return (measurements_by_band, startup_s, peak_vram_mib)."""
    if not bm_path.exists():
        return [], None, None
    try:
        bm = json.loads(bm_path.read_text(errors="replace"))
    except Exception:
        return [], None, None

    by_band: dict[str, dict[str, Any]] = {}
    startup_s = None
    vram_mib = None

    def pick_cand(vals: list[Any]) -> float | None:
        return float(vals[1]) if len(vals) >= 2 and isinstance(vals[1], (int, float)) else None

    def pick_base(vals: list[Any]) -> float | None:
        nums = [float(vals[i]) for i in (0, 2) if i < len(vals) and isinstance(vals[i], (int, float))]
        return sum(nums) / len(nums) if nums else None

    for sec in bm.get("sections", []):
        st = str(sec.get("title") or "").lower()
        for r in sec.get("rows", []):
            lbl = str(r.get("label") or "")
            vals = r.get("values", [])
            cand = pick_cand(vals)
            base = pick_base(vals)
            if "other" in st:
                if "startup" in lbl.lower() and cand is not None:
                    startup_s = round(cand, 2)
                elif "gpu peak" in lbl.lower() and cand is not None:
                    vram_mib = round(cand, 1)
                continue
            m = re.match(r"^([\d,]+)\s+tokens", lbl)
            if not m or cand is None:
                continue
            toks = int(m.group(1).replace(",", ""))
            band = token_to_band(toks)
            slot = by_band.setdefault(band, {"band": band, "actual_input_tokens": toks, "decode_tok_s": None, "prompt_tok_s": None, "ttft_s": None, "base_decode": None, "base_prefill": None, "tuned_prefill": None, "tuned_decode": None})
            if st == "decode" and slot["decode_tok_s"] is None:
                slot["decode_tok_s"] = round(cand, 2)
                if base is not None:
                    slot["base_decode"] = round(base, 2)
            elif st == "prefill" and slot["prompt_tok_s"] is None:
                slot["prompt_tok_s"] = round(cand, 1)
                if base is not None:
                    slot["base_prefill"] = round(base, 1)
            elif "time to first token" in st and slot["ttft_s"] is None:
                slot["ttft_s"] = round(cand, 3)

    # Attach tuned prefill/decode metrics if present
    band_to_tuned_keys = {
        "short": ("Decode (tok/s)", None),
        "4K": ("4K decode (tok/s)", "4K prefill (tok/s)"),
        "8K": ("8K decode (tok/s)", "8K prefill (tok/s)"),
        "16K": ("16K decode (tok/s)", "16K prefill (tok/s)"),
        "32K": ("32K decode (tok/s)", "32K prefill (tok/s)"),
        "64K": ("64K decode (tok/s)", "64K prefill (tok/s)"),
        "128K": ("127K decode (tok/s)", "127K prefill (tok/s)"),
    }
    for b, slot in by_band.items():
        dk, pk = band_to_tuned_keys.get(b, (None, None))
        if dk and dk in tuned:
            slot["tuned_decode"] = round(tuned[dk], 2)
        if pk and pk in tuned:
            slot["tuned_prefill"] = round(tuned[pk], 1)

    order = ["short", "4K", "8K", "16K", "32K", "64K", "128K"]
    out = [by_band[b] for b in order if b in by_band and (by_band[b]["decode_tok_s"] is not None or by_band[b]["prompt_tok_s"] is not None)]
    return out, startup_s, vram_mib


def collect_portfolio_data() -> dict[str, Any]:
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute("SELECT id, state, updated, payload FROM jobs ORDER BY updated DESC").fetchall()
    finally:
        con.close()

    models_map: dict[str, dict[str, Any]] = {}
    active_jobs: list[dict[str, Any]] = []
    recent_failures: list[dict[str, Any]] = []
    completed_jobs = 0
    seen_model_runtime: dict[tuple[str, str, str], bool] = {}

    for jid, state, updated, raw in rows:
        try:
            payload = json.loads(raw)
        except Exception:
            continue
        src = short_source(str(payload.get("source") or "?"))
        rel = str((payload.get("release") or {}).get("label") or "?")
        profile = payload.get("profile") or {}
        fixture = profile.get("fixture") or profile.get("model") or ""
        model_file = Path(str(fixture)).name if fixture else ""

        jdir = RUNS_DIR / jid
        latest_dir = None
        if jdir.exists():
            atts = sorted([d for d in jdir.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda d: int(d.name))
            if atts:
                latest_dir = atts[-1]

        if not model_file and latest_dir and (latest_dir / "models.json").exists():
            try:
                mj = json.loads((latest_dir / "models.json").read_text(errors="replace"))
                for v in mj.values():
                    if isinstance(v, str) and v:
                        model_file = Path(v).name
                        break
            except Exception:
                pass
        if not model_file:
            continue
        # Focus on the real benchmarked model families (skip synthetic/unrelated fixtures)
        if not (model_file.endswith(".gguf") or model_file.endswith(".strata")):
            continue
        if "Inkling-2-Mini-Abliterated" in model_file or len(model_file) > 60:
            continue

        summary = None
        if latest_dir and (latest_dir / "summary.json").exists():
            try:
                summary = json.loads((latest_dir / "summary.json").read_text(errors="replace"))
            except Exception:
                pass

        eng_name = ENGINE_SHORT.get(src, src)
        runtime_label = f"{eng_name} · {rel}"
        age_s = max(0, int(time.time() - float(updated or time.time())))

        if state in ("running", "queued"):
            prog = None
            if latest_dir and (latest_dir / "progress.json").exists():
                try:
                    prog = json.loads((latest_dir / "progress.json").read_text(errors="replace"))
                except Exception:
                    pass
            active_jobs.append({
                "id": jid[:8],
                "state": state,
                "engine": eng_name,
                "release": rel,
                "model": MODEL_SHORT.get(model_file, model_file),
                "age_s": age_s,
                "stage": (prog or {}).get("stage") or state,
                "last": (prog or {}).get("last") or "",
            })

        if state in ("improved", "regressed", "inconclusive"):
            completed_jobs += 1

        # Deduplicate to latest job per (model, engine, release)
        key = (model_file, src, rel)
        if key in seen_model_runtime:
            continue
        seen_model_runtime[key] = True

        tuned = parse_tuned_metrics(latest_dir) if latest_dir else {}
        measurements, startup_s, vram_mib = parse_measurements_from_bm(latest_dir / "benchmark-metrics.json", tuned) if latest_dir else ([], None, None)
        err_msg = extract_error_line(latest_dir, summary) if state in ("failed", "regressed") else ""

        if state == "failed" and age_s < 86400 and len(recent_failures) < 4:
            recent_failures.append({
                "id": jid[:8],
                "engine": eng_name,
                "release": rel,
                "model": MODEL_SHORT.get(model_file, model_file),
                "error": err_msg or "Failed (inspect worker.log)",
                "age_s": age_s,
            })

        if not measurements and state not in ("running", "queued", "failed"):
            continue

        ctx = int(profile.get("context_size") or 131072)
        m_entry = models_map.setdefault(model_file, {
            "id": re.sub(r"[^a-z0-9]+", "-", model_file.lower()).strip("-"),
            "name": model_file,
            "short": MODEL_SHORT.get(model_file, model_file),
            "context": ctx,
            "attempts": [],
        })
        m_entry["context"] = max(m_entry["context"], ctx)
        m_entry["attempts"].append({
            "id": jid[:8],
            "engine": runtime_label,
            "runtime": f"{src}:{rel}",
            "source": src,
            "release": rel,
            "state": state,
            "verdict": state,
            "allocated_context": ctx,
            "startup_s": startup_s,
            "peak_board_vram_mib": vram_mib,
            "has_tuned": bool(tuned),
            "error": err_msg,
            "measurements": measurements,
            "result": "Scored" if measurements else state.capitalize(),
        })

    # Prioritize Qwen3.5-9B-Q4_K_M first, then models with the most scored runs
    def model_rank(m: dict[str, Any]) -> tuple[int, int, str]:
        scored_n = sum(1 for a in m["attempts"] if a["measurements"])
        if m["name"] == "Qwen3.5-9B-Q4_K_M.gguf":
            return (0, -scored_n, m["name"])
        if "Inkling-2-Mini" in m["name"]:
            return (1, -scored_n, m["name"])
        return (2 if scored_n else 3, -scored_n, m["name"])

    models = [m for m in sorted(models_map.values(), key=model_rank) if any(a["measurements"] for a in m["attempts"])]
    for m in models:
        m["attempts"].sort(key=lambda a: (0 if a["measurements"] else 1, -(next((x["decode_tok_s"] or 0 for x in a["measurements"] if x["band"] == "4K"), 0))))

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "date_label": datetime.now().strftime("%b %-d, %Y"),
        "host": socket.gethostname(),
        "gpu": "AMD Radeon RX 9070 XT 16 GB",
        "revision": git_rev(),
        "jobs_completed": completed_jobs,
        "active_jobs": active_jobs,
        "recent_failures": recent_failures,
        "models": models,
    }


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Autobench Portfolio · RX 9070 XT</title>
<style>
:root {
  color-scheme: light dark;
  --paper: #f2f5f9; --panel: #fff; --ink: #17223b; --dim: #53627a;
  --rule: #dbe3ee; --track: #e8edf5; --blue: #254ad9; --teal: #087e72;
  --blue-pale: #e8efff; --teal-pale: #ddf3ec; --amber: #86530b; --amber-pale: #fff2d7;
  --rose: #be123c; --rose-pale: #ffe4e6;
  --hero: #14244e; --hero-alt: #284892; --hero-ink: #f6f8ff; --hero-dim: #c5d2f7;
  --mono: ui-monospace, "Cascadia Code", Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --paper: #111827; --panel: #182239; --ink: #f3f6ff; --dim: #b5c3db;
    --rule: #344159; --track: #27344b; --blue: #a1b6ff; --teal: #67dbc3;
    --blue-pale: #293a69; --teal-pale: #183f40; --amber: #ffd498; --amber-pale: #463423;
    --rose: #fda4af; --rose-pale: #4c1d2c;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 15px/1.5 system-ui, sans-serif; }
main { width: min(1136px, calc(100% - 40px)); margin: 36px auto 56px; }
.hero {
  background: linear-gradient(116deg,var(--hero),var(--hero-alt));
  color: var(--hero-ink); border-radius: 22px; padding: clamp(24px,5vw,56px);
}
.hero p { color: var(--hero-dim); }
.kicker { font: 650 .74rem/1.4 var(--mono); letter-spacing: .12em; text-transform: uppercase; margin: 0; }
h1 { margin: .12em 0 .16em; font-size: clamp(2.2rem,5.8vw,4.4rem); letter-spacing: -.065em; line-height: 1.03; text-wrap: balance; }
h2 { margin: 0; font-size: clamp(1.4rem,3vw,1.95rem); letter-spacing: -.04em; line-height: 1.15; }
h3 { margin: 0 0 .4rem; font-size: 1rem; }
.hero .subtitle { margin: 0; font-size: clamp(.95rem,2vw,1.12rem); }
.stats { display: grid; grid-template-columns: repeat(3,1fr); margin: 26px 0 0; gap: 12px; }
.stats div { display: flex; flex-direction: column; border-top: 1px solid #a4b8ff64; padding: 12px 0 0; }
.stats dt { color: var(--hero-dim); font-size: .82rem; }
.stats dd { order: -1; margin: 0; font: 620 clamp(1.35rem,3.4vw,2.4rem)/1.2 var(--mono); }
section { margin-top: 22px; padding: clamp(18px,3.5vw,34px); border: 1px solid var(--rule); background: var(--panel); border-radius: 18px; }
p { margin: 9px 0; }
.muted { color: var(--dim); }
.hero-figures { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 20px; }
.plot { background: var(--paper); padding: 16px; border-radius: 12px; }
.plot p { margin: 0 0 13px; font-size: .83rem; }
.comparison { display: grid; grid-template-columns: 5.5em minmax(25px,1fr) 6.4em; gap: 9px; align-items: center; margin: 9px 0; font-size: .86rem; }
.comparison strong { text-align: right; font: 650 .86rem/1.4 var(--mono); white-space: nowrap; }
.track { background: var(--track); border-radius: 5px; height: 10px; overflow: hidden; }
.track i { display: block; height: 100%; width: var(--w); background: var(--blue); border-radius: 5px; }
.track .second, .ttft .track i { background: var(--teal); }
.axis { display: flex; justify-content: space-between; padding: 0 6.8em 0 6em; color: var(--dim); font: .72rem/1.4 var(--mono); }
.note { color: var(--dim); font-size: .82rem; margin: 14px 0 0; }
.table-wrap { overflow-x: auto; margin-top: 14px; }
table { font-variant-numeric: tabular-nums; border-collapse: collapse; width: 100%; }
thead th { padding: 9px 8px; color: var(--dim); font-size: .77rem; white-space: nowrap; }
tbody th, td { border-top: 1px solid var(--rule); padding: 8px; }
th { text-align: left; }
.coverage td { text-align: center; width: 11%; }
.coverage tbody th { font-size: .9rem; font-weight: 600; }
.coverage thead th:nth-child(n+2) { text-align: center; }
.cell { display: inline-flex; gap: 4px; justify-content: center; align-items: center; min-width: 40px; padding: 4px 8px; border: 1px solid transparent; border-radius: 7px; background: var(--blue-pale); color: var(--blue); font: 650 .87rem/1.35 var(--mono); }
.cell:hover { border-color: currentColor; cursor: pointer; }
.cell.gap { background: var(--amber-pale); color: var(--amber); }
.flag { color: var(--amber); }
.empty { color: var(--dim); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; color: var(--dim); font-size: .82rem; margin: 10px 0 0; }
.legend span { display: flex; align-items: center; gap: 6px; }
.legend i { width: 9px; height: 9px; border-radius: 3px; display: inline-block; background: var(--blue); }
.legend .warning { background: var(--amber); }
.controls { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 12px; margin-top: 16px; }
label { display: grid; gap: 4px; color: var(--dim); font-size: .79rem; font-weight: 650; max-width: 100%; }
select { max-width: 100%; border: 1px solid var(--rule); color: var(--ink); background: var(--paper); padding: 8px; border-radius: 7px; font: inherit; font-size: .87rem; }
select:focus-visible, button:focus-visible, summary:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
.model-control { flex: 2 1 300px; }
.band-control { flex: 1 1 160px; }
.explore-table { min-width: 640px; font-size: .85rem; }
.explore-table th, .explore-table td { white-space: nowrap; }
.explore-table td { text-align: right; }
.explore-table td:first-child { text-align: left; }
.metrics { background: var(--paper); border-radius: 10px; padding: 4px 13px 12px; }
.metric-bar { margin-top: 9px; }
.metric-name { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; font-size: .84rem; }
.metric-name b { font: 650 .85rem/1.4 var(--mono); white-space: nowrap; }
.metric-bar .track { height: 5px; margin-top: 2px; }
.badge { display: inline-block; padding: 2px 7px; border-radius: 5px; font: 650 .73rem/1.3 var(--mono); text-transform: uppercase; }
.b-imp { background: var(--teal-pale); color: var(--teal); }
.b-reg, .b-fail { background: var(--rose-pale); color: var(--rose); }
.b-run { background: var(--amber-pale); color: var(--amber); }
.b-inc { background: var(--track); color: var(--dim); }
.status-list { display: grid; gap: 8px; margin-top: 12px; }
.status-row { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; padding: 10px 12px; border-radius: 10px; background: var(--paper); font-size: .86rem; flex-wrap: wrap; }
.status-err { color: var(--rose); font: .78rem/1.4 var(--mono); margin-top: 4px; width: 100%; }
.outcomes { padding-left: 1.2rem; margin: 10px 0 0; color: var(--dim); }
.outcomes li { margin: 5px 0; }
details { margin-top: 12px; }
summary { color: var(--blue); cursor: pointer; font-weight: 650; }
footer { margin: 18px 3px 0; font-size: .82rem; color: var(--dim); }
@media (max-width: 600px) {
  main { width: calc(100% - 20px); margin: 10px auto 32px; }
  .hero-figures { grid-template-columns: 1fr; gap: 10px; }
  .hero { border-radius: 16px; }
  .stats { gap: 7px; }
  .stats dt { font-size: .72rem; }
  .coverage th, .coverage td { padding: 7px 3px; }
  .coverage tbody th { font-size: .78rem; }
  .cell { min-width: 0; padding: 3px 6px; font-size: .79rem; }
  .coverage thead th { font-size: .7rem; }
}
</style>
</head>
<body>
<main>
<header class="hero">
  <p class="kicker" id="kicker">Autobench portfolio</p>
  <h1>Local inference at long context</h1>
  <p class="subtitle" id="subtitle">4K–128K matched &amp; tuned A/B probes on AMD Radeon RX 9070 XT 16 GB</p>
  <dl class="stats">
    <div><dt>Models tested</dt><dd id="modelCount">0</dd></div>
    <div><dt>Scored model–runtime pairs</dt><dd id="pairCount">0</dd></div>
    <div><dt>Jobs completed</dt><dd id="jobCount">0</dd></div>
  </dl>
</header>

<section aria-labelledby="featured-heading">
  <h2 id="featured-heading">Qwen3.5-9B from 4K to 128K</h2>
  <p class="muted" id="featuredSub">Q4_K_M · ggml-org/llama.cpp v1.1.1 (matched &amp; tuned) vs RustingStrata crossover</p>
  <div class="hero-figures" id="heroPlots"></div>
  <p class="note" id="heroNote"></p>
</section>

<section aria-labelledby="coverage-heading">
  <h2 id="coverage-heading">Where each model scored</h2>
  <p class="muted">Select a cell to inspect the engine measurements, tuned deltas, and run outcomes.</p>
  <div class="table-wrap">
    <table class="coverage">
      <thead><tr><th scope="col">Model</th><th scope="col">4K</th><th scope="col">8K</th><th scope="col">16K</th><th scope="col">32K</th><th scope="col">64K</th><th scope="col">128K</th></tr></thead>
      <tbody id="grid"></tbody>
    </table>
  </div>
  <div class="legend">
    <span><i></i>Scored runtime count</span>
    <span><i class="warning"></i>Includes regression or failed run</span>
    <span>— No probe shown</span>
  </div>
  <p class="note" id="coverageNote"></p>
</section>

<section id="explorer" aria-labelledby="explorer-heading">
  <h2 id="explorer-heading" tabindex="-1">Compare engines</h2>
  <div class="controls">
    <label class="model-control">Model<select id="model"></select></label>
    <label class="band-control">Input workload<select id="band"></select></label>
  </div>
  <div id="comparison" aria-live="polite"></div>
  <details id="history">
    <summary>Attempt history &amp; error diagnostics for this model</summary>
    <div id="attempts" class="table-wrap"></div>
  </details>
</section>

<section id="liveSection" style="display:none" aria-labelledby="live-heading">
  <h2 id="live-heading">Active pipeline &amp; recent errors</h2>
  <p class="muted" id="liveSub"></p>
  <div class="status-list" id="liveList"></div>
</section>

<footer>
  <p id="footerMeta"></p>
  <p>Matched runs use identical default flags across baseline and candidate arms (ABA bracket). Tuned runs apply the profile's tuning sweep (--batch-size 2048, --ubatch-size 512) when accepted over matched defaults.</p>
</footer>
</main>
<script id="portfolio" type="application/json">__PORTFOLIO_JSON__</script>
<script>
'use strict';
const data = JSON.parse(document.getElementById('portfolio').textContent);
const byId = id => document.getElementById(id);
const fmt = n => n == null ? '—' : Intl.NumberFormat('en-US').format(Math.round(n));
const fixed = (n, p = 1) => n == null ? '—' : Number(n).toFixed(p);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const bands = ['4K', '8K', '16K', '32K', '64K', '128K'];
const bandLabels = {
  'short': 'Short prompt (<1K)',
  '4K': 'Near 4K input',
  '8K': 'Near 8K input',
  '16K': 'Near 16K input',
  '32K': 'Near 32K input',
  '64K': 'Near 64K input',
  '128K': 'Near 128K input',
};
const niceMax = v => {
  if (!v || v <= 0) return 100;
  const pow = 10 ** Math.floor(Math.log10(v));
  for (const s of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
    if (s * pow >= v * 1.05) return Math.round(s * pow);
  }
  return Math.ceil(v);
};
const bar = (val, max, second = false) =>
  `<div class="track"><i class="${second ? 'second' : ''}" style="--w:${Math.min(100, (val / max) * 100).toFixed(1)}%"></i></div>`;
const badge = v => {
  const cls = v === 'improved' ? 'b-imp' : (v === 'regressed' || v === 'failed') ? 'b-reg' : (v === 'running' || v === 'queued') ? 'b-run' : 'b-inc';
  return `<span class="badge ${cls}">${esc(v === 'inconclusive' ? 'noise' : v)}</span>`;
};
const table = (headers, rows, caption) =>
  `<table class="explore-table"><caption style="position:absolute;left:-9999px">${esc(caption)}</caption><thead><tr>${headers.map(h => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;

const activeTxt = data.active_jobs?.length ? ` · Live: ${data.active_jobs[0].engine} (${data.active_jobs[0].stage})` : '';
byId('kicker').textContent = `Autobench portfolio · ${data.date_label} · ${data.host}${activeTxt}`;
byId('subtitle').textContent = `4K–128K matched & tuned A/B probes on ${data.gpu}`;
byId('modelCount').textContent = data.models.length;
const scoredPairs = data.models.reduce((acc, m) => acc + m.attempts.filter(a => a.measurements.length).length, 0);
byId('pairCount').textContent = scoredPairs;
byId('jobCount').textContent = data.jobs_completed;
byId('footerMeta').textContent = `Updated ${data.generated_utc} on ${data.host} (${data.gpu}) · Autobench revision ${data.revision}.`;

// Active pipeline & recent errors
const liveRows = [
  ...(data.active_jobs || []).map(j => `
    <div class="status-row">
      <div>${badge(j.state)} <strong>${esc(j.engine)}</strong> <span class="muted">${esc(j.release)} · ${esc(j.model)}</span></div>
      <span class="muted" style="font-family:var(--mono);font-size:.8rem">#${esc(j.id)} · stage: ${esc(j.stage)} · ${Math.round(j.age_s/60)}m</span>
    </div>`),
  ...(data.recent_failures || []).slice(0, 4).map(f => `
    <div class="status-row">
      <div>${badge('failed')} <strong>${esc(f.engine)}</strong> <span class="muted">${esc(f.release)} · ${esc(f.model)}</span></div>
      <span class="muted" style="font-family:var(--mono);font-size:.8rem">#${esc(f.id)}</span>
      <div class="status-err">${esc(f.error)}</div>
    </div>`),
];
if (liveRows.length) {
  byId('liveSection').style.display = 'block';
  byId('liveSub').textContent = `${data.active_jobs.length} active/queued · ${data.recent_failures.length} recent failure(s)`;
  byId('liveList').innerHTML = liveRows.join('');
}

// Featured Qwen3.5-9B section
const qwen = data.models[0];
if (qwen) {
  const llama = qwen.attempts.find(a => a.source === 'ggml-org/llama.cpp' && a.measurements.length) || qwen.attempts.find(a => a.measurements.length);
  const rust = qwen.attempts.find(a => a.source === 'rustingstudio/rustingstrata' && a.measurements.length);
  if (llama) {
    const m4 = llama.measurements.find(x => x.band === '4K');
    const m128 = llama.measurements.find(x => x.band === '128K');
    const r128 = rust?.measurements.find(x => x.band === '128K');
    const decRows = [
      m4 && { lbl: '4K llama', val: m4.decode_tok_s, second: false },
      m128 && { lbl: '128K llama', val: m128.decode_tok_s, second: true },
      r128 && { lbl: '128K Rust', val: r128.decode_tok_s, second: true },
    ].filter(Boolean);
    const ppRows = [
      m4 && { lbl: '4K match', val: m4.prompt_tok_s, second: false },
      m4?.tuned_prefill && { lbl: '4K tuned', val: m4.tuned_prefill, second: true },
      m128 && { lbl: '128K match', val: m128.prompt_tok_s, second: false },
      m128?.tuned_prefill && { lbl: '128K tuned', val: m128.tuned_prefill, second: true },
    ].filter(Boolean);
    const maxDec = niceMax(Math.max(...decRows.map(r => r.val), 90));
    const maxPP = niceMax(Math.max(...ppRows.map(r => r.val), 4000));
    byId('heroPlots').innerHTML = `
      <div class="plot">
        <h3>Decode throughput</h3>
        <p class="muted">Tokens/second · higher is faster</p>
        ${decRows.map(r => `<div class="comparison"><span>${esc(r.lbl)}</span>${bar(r.val, maxDec, r.second)}<strong>${fixed(r.val, 1)} tok/s</strong></div>`).join('')}
        <div class="axis"><span>0</span><span>${maxDec}</span></div>
      </div>
      <div class="plot ttft">
        <h3>Prefill throughput</h3>
        <p class="muted">Tokens/second · higher is faster</p>
        ${ppRows.map(r => `<div class="comparison"><span>${esc(r.lbl)}</span>${bar(r.val, maxPP, r.second)}<strong>${fmt(r.val)} tok/s</strong></div>`).join('')}
        <div class="axis"><span>0</span><span>${fmt(maxPP)}</span></div>
      </div>`;
    byId('heroNote').textContent = `llama.cpp v1.1.1 leads prefill across 4K–128K (up to ${fmt(m4?.tuned_prefill || m4?.prompt_tok_s)} tok/s tuned at 4K and ${fmt(m128?.tuned_prefill || m128?.prompt_tok_s)} tok/s at 128K). RustingStrata crosses over on decode past ~48K (${fixed(r128?.decode_tok_s, 1)} vs ${fixed(m128?.decode_tok_s, 1)} tok/s at 128K) with 1.24s cold startup.`;
  }
}

function scoredFor(model, band) {
  const out = [];
  for (const a of model.attempts) {
    const pt = a.measurements.find(x => x.band === band);
    if (pt) out.push({ attempt: a, ...pt });
  }
  return out;
}

byId('grid').innerHTML = data.models.map(m => {
  const hasFail = m.attempts.some(a => a.state === 'failed' || a.state === 'regressed');
  return `<tr><th scope="row" title="${esc(m.name)}">${esc(m.short)}</th>${bands.map(b => {
    const pts = scoredFor(m, b);
    const count = pts.length;
    const warn = pts.some(p => p.attempt.state === 'regressed') || (count === 0 && hasFail);
    if (!count && !hasFail) return '<td class="empty">—</td>';
    if (!count) return '<td class="empty">—</td>';
    return `<td><button type="button" class="cell" data-model="${esc(m.id)}" data-band="${b}">${count}${warn ? '<span class="flag">·</span>' : ''}</button></td>`;
  }).join('')}</tr>`;
}).join('');
byId('coverageNote').textContent = 'Counts reflect distinct engine–release runs scored at each context length on RX 9070 XT 16 GB.';

const modelSel = byId('model');
const bandSel = byId('band');
modelSel.innerHTML = data.models.map(m => `<option value="${esc(m.id)}">${esc(m.short)} (${esc(m.name)})</option>`).join('');

function selectWorkload(model, band) {
  if (!model) return;
  const avail = Object.keys(bandLabels).filter(b => scoredFor(model, b).length > 0);
  bandSel.innerHTML = (avail.length ? avail : ['4K']).map(b => `<option value="${b}">${bandLabels[b] || b}</option>`).join('');
  modelSel.value = model.id;
  bandSel.value = avail.includes(band) ? band : (avail.includes('4K') ? '4K' : avail[0]);
  renderComparison();
}

function renderComparison() {
  const m = data.models.find(x => x.id === modelSel.value);
  if (!m) return;
  const b = bandSel.value;
  const pts = scoredFor(m, b);
  const metricPlot = (field, label, detail, lowerBetter = false) => {
    const valid = pts.filter(p => p[field] != null);
    if (!valid.length) return '';
    const max = niceMax(Math.max(...valid.map(p => p[field])));
    const sorted = [...valid].sort((a, z) => lowerBetter ? a[field] - z[field] : z[field] - a[field]);
    return `<div class="metrics ${lowerBetter ? 'ttft' : ''}">
      <h3 style="margin-top:8px">${label}</h3><p class="note" style="margin:0">${detail} · 0–${fmt(max)}</p>
      ${sorted.map(p => `<div class="metric-bar"><div class="metric-name"><span>${esc(p.attempt.engine)}</span><b>${lowerBetter ? fixed(p[field], 2) : (max >= 500 ? fmt(p[field]) : fixed(p[field], 1))}</b></div>${bar(p[field], max)}</div>`).join('')}
    </div>`;
  };
  const charts = pts.length ? `<div class="hero-figures">
    ${metricPlot('decode_tok_s', 'Decode throughput', 'Tokens/second · higher is faster', false)}
    ${pts.some(p => p.prompt_tok_s != null) ? metricPlot('prompt_tok_s', 'Prefill throughput', 'Tokens/second · higher is faster', false) : metricPlot('ttft_s', 'Time to first token', 'Seconds · lower is faster', true)}
    </div><div class="table-wrap">${table(
      ['Runtime', 'Verdict', 'Decode tok/s', 'Prefill tok/s', 'Tuned PP', 'First token s', 'Boot s', 'Peak VRAM'],
      [...pts].sort((a, z) => (z.decode_tok_s || 0) - (a.decode_tok_s || 0)).map(p => [
        esc(p.attempt.engine),
        badge(p.attempt.verdict),
        fixed(p.decode_tok_s, 1),
        fmt(p.prompt_tok_s),
        p.tuned_prefill ? `<strong>${fmt(p.tuned_prefill)}</strong>` : '—',
        fixed(p.ttft_s, 2),
        p.attempt.startup_s != null ? `${fixed(p.attempt.startup_s, 2)}s` : '—',
        p.attempt.peak_board_vram_mib != null ? `${(p.attempt.peak_board_vram_mib / 1024).toFixed(2)} GiB` : '—',
      ]), 'Measured timings')}</div>` : '<p class="muted">No scored timings for this workload yet.</p>';

  const notes = m.attempts.filter(a => a.error || a.state === 'running' || a.state === 'queued')
    .map(a => `<li>${badge(a.state)} <strong>${esc(a.engine)}</strong>${a.error ? ` — <span style="font-family:var(--mono);font-size:.82rem">${esc(a.error)}</span>` : ''}</li>`);
  byId('comparison').innerHTML = charts + (notes.length ? `<ul class="outcomes">${notes.join('')}</ul>` : '');

  byId('attempts').innerHTML = table(
    ['Runtime', 'State', 'Context', 'Boot', 'Peak VRAM', 'Notes / Error'],
    m.attempts.map(a => [
      esc(a.engine),
      badge(a.state),
      fmt(a.allocated_context),
      a.startup_s != null ? `${fixed(a.startup_s, 2)}s` : '—',
      a.peak_board_vram_mib != null ? `${(a.peak_board_vram_mib / 1024).toFixed(2)} GiB` : '—',
      `<span style="white-space:normal;font-size:.8rem;color:var(--dim)">${esc(a.error || (a.has_tuned ? 'Matched + tuned sweep accepted' : a.result))}</span>`,
    ]), 'Attempt history');
}

modelSel.addEventListener('change', () => selectWorkload(data.models.find(x => x.id === modelSel.value), bandSel.value));
bandSel.addEventListener('change', renderComparison);
byId('grid').addEventListener('click', ev => {
  const btn = ev.target.closest('button');
  if (!btn) return;
  selectWorkload(data.models.find(x => x.id === btn.dataset.model), btn.dataset.band);
  byId('explorer-heading').focus();
  byId('explorer').scrollIntoView({ block: 'start' });
});
selectWorkload(qwen, '4K');
</script>
</body>
</html>
"""


def render_html(portfolio: dict[str, Any]) -> str:
    payload = json.dumps(portfolio, separators=(",", ":")).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__PORTFOLIO_JSON__", payload)


def canvi_request(base_url: str, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/api" + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"X-Canvi": "1"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def content_digest(portfolio: dict[str, Any]) -> str:
    """Stable hash ignoring wall-clock timestamps so timers only publish real state changes."""
    stable = {
        "jobs_completed": portfolio["jobs_completed"],
        "active_jobs": [{k: v for k, v in j.items() if k != "age_s"} for j in portfolio["active_jobs"]],
        "recent_failures": [{k: v for k, v in f.items() if k != "age_s"} for f in portfolio["recent_failures"]],
        "models": portfolio["models"],
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def publish_to_canvi(html: str, digest: str, base_url: str, title: str, msg: str, force: bool = False) -> dict[str, Any]:
    state: dict[str, Any] = {}
    if CANVI_STATE_PATH.exists():
        try:
            state = json.loads(CANVI_STATE_PATH.read_text(errors="replace"))
        except Exception:
            state = {}

    art_id = state.get("id")
    if art_id and not force and state.get("last_sha256") == digest:
        return {"skipped": True, "id": art_id, "url": f"{base_url.rstrip('/')}/a/{art_id}", "sha256": digest}

    if not art_id:
        created = canvi_request(base_url, "POST", "/a", {"title": title})
        art_id = (created.get("artifact") or created).get("id")
        if not art_id:
            raise RuntimeError(f"Unexpected Canvi create response: {created}")
        head = 0
    else:
        meta = canvi_request(base_url, "GET", f"/a/{art_id}")
        head = int(meta.get("head") or 0)

    qs = urllib.parse.urlencode({"base": str(head), "msg": msg})
    res = canvi_request(base_url, "POST", f"/a/{art_id}/v?{qs}", {"files": {"index.html": html}})

    CANVI_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CANVI_STATE_PATH.write_text(json.dumps({
        "base_url": base_url.rstrip("/"),
        "id": art_id,
        "title": title,
        "last_sha256": digest,
        "updated": time.time(),
    }, indent=2) + "\n")
    return {"skipped": False, "id": art_id, "url": f"{base_url.rstrip('/')}/a/{art_id}", "version": res.get("version") or (head + 1), "sha256": digest}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and publish Autobench Portfolio to Canvi")
    ap.add_argument("--out", type=Path, default=STATE_DIR / "portfolio.html", help="Local HTML output path")
    ap.add_argument("--publish", action="store_true", help="Publish to Canvi")
    ap.add_argument("--force", action="store_true", help="Publish even if HTML hash is unchanged")
    ap.add_argument("--url", default=DEFAULT_CANVI_URL, help="Canvi server base URL")
    ap.add_argument("--title", default="Autobench Portfolio · RX 9070 XT", help="Canvi artifact title")
    ap.add_argument("--msg", default="", help="Canvi version message")
    args = ap.parse_args()

    portfolio = collect_portfolio_data()
    html = render_html(portfolio)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")

    msg = args.msg or (
        f"{len(portfolio['models'])} models, {portfolio['jobs_completed']} jobs"
        + (f", {len(portfolio['active_jobs'])} active" if portfolio["active_jobs"] else "")
    )
    if args.publish:
        digest = content_digest(portfolio)
        res = publish_to_canvi(html, digest, args.url, args.title, msg, force=args.force)
        print(json.dumps(res))
    else:
        print(f"Wrote {args.out} ({len(html)} bytes, {len(portfolio['models'])} models)")


if __name__ == "__main__":
    main()
