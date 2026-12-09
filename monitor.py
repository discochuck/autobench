#!/usr/bin/env python3
"""Autobench Live Monitor — fast, zero-dependency live dashboard server.

Serves a snappy real-time web UI and JSON API for monitoring Autobench runs,
live metrics, VRAM telemetry, container/worker logs, and error diagnostics.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / ".autobench"
DB_PATH = STATE_DIR / "state.sqlite"
RUNS_DIR = STATE_DIR / "runs"
UI_PATH = ROOT / "monitor_ui.html"

JOB_ID_RE = re.compile(r"^[a-f0-9]{8,64}$")
SAMPLE_RE = re.compile(r"SAMPLE\s+(\S+)\s+(\d+)\s+([0-9.]+)")
TOKEN_PROGRESS_RE = re.compile(r"timestamp=(\d+)[^\n]*\bp0=(\d+)")
N_TOKENS_RE = re.compile(r"n_tokens\s*=\s*(\d+)")
GRAPH_SPLITS_RE = re.compile(r"graph splits\s*=\s*(\d+)")
ERROR_PATTERNS = re.compile(
    r"(Traceback|Error:|Exception|FATAL|CRITICAL|nonfinite|out of memory|OOM|CUDA error|HIP error|"
    r"CalledProcessError|404 Not Found|timed out|failed quality gate|AssertionError|Segmentation fault|"
    r"ModuleNotFoundError|FileNotFoundError|exit status [1-9]|returned non-zero)",
    re.IGNORECASE,
)
WARN_PATTERNS = re.compile(
    r"(graph splits\s*=\s*[2-9]|graph splits\s*=\s*\d{2,}|unhealthy|WARNING|regressed|retrying|skip)",
    re.IGNORECASE,
)


def short_source(src: str) -> str:
    return src.removeprefix("huggingface.co/").removeprefix("github.com/")


def extract_model_name(profile: dict[str, Any], job_dir: Path | None = None) -> str:
    fixture = profile.get("fixture") or profile.get("model") or ""
    if fixture:
        return Path(str(fixture)).name
    if job_dir:
        models_file = job_dir / "models.json"
        if models_file.exists():
            try:
                m = json.loads(models_file.read_text(errors="replace"))
                if isinstance(m, dict):
                    for v in m.values():
                        if isinstance(v, str) and v:
                            return Path(v).name
            except Exception:
                pass
    wl = str(profile.get("workload") or "")
    for known in ("Qwen3.5-9B", "Inkling-2-Mini", "Offrail-27B", "Qwen3.8-27B", "Qwen4-35B"):
        if known.lower() in wl.lower():
            return known
    return wl[:28] if wl else "unknown"


def read_tail_text(path: Path, max_bytes: int = 196608, max_lines: int = 400) -> str:
    if not path.exists() or not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
                raw = f.read()
                nl = raw.find(b"\n")
                if nl != -1:
                    raw = raw[nl + 1 :]
            else:
                raw = f.read()
        text = raw.decode("utf-8", errors="replace")
        lines = text.splitlines()
        if len(lines) > max_lines:
            lines = lines[-max_lines:]
        return "\n".join(lines)
    except Exception:
        return ""


def read_memory_tail(path: Path, max_points: int = 120) -> dict[str, Any]:
    if not path.exists():
        return {"points": [], "latest": None, "peak_gib": None}
    text = read_tail_text(path, max_bytes=98304, max_lines=600)
    rows: list[dict[str, float]] = []
    peak_used = 0.0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
            total = float(d.get("gpu_total") or 0)
            free = float(d.get("gpu_free") or 0)
            if total > 0:
                used = max(0.0, total - free) / (1024**3)
                tot_g = total / (1024**3)
                host_g = float(d.get("host_available") or 0) / (1024**3)
                t = float(d.get("time") or 0)
                if used > peak_used:
                    peak_used = used
                rows.append({"t": round(t, 1), "used_gib": round(used, 2), "total_gib": round(tot_g, 2), "host_free_gib": round(host_g, 2)})
        except Exception:
            continue
    if not rows:
        return {"points": [], "latest": None, "peak_gib": None}
    # Downsample smoothly if > max_points
    if len(rows) > max_points:
        step = len(rows) / max_points
        pts = [rows[int(i * step)] for i in range(max_points - 1)] + [rows[-1]]
    else:
        pts = rows
    return {"points": pts, "latest": rows[-1], "peak_gib": round(peak_used, 2)}


def parse_worker_samples(text: str) -> dict[str, Any]:
    by_side: dict[str, list[float]] = {}
    for m in SAMPLE_RE.finditer(text):
        side, _idx, val = m.group(1), m.group(2), float(m.group(3))
        by_side.setdefault(side, []).append(val)
    summary: dict[str, Any] = {}
    for side, vals in by_side.items():
        if vals:
            s = sorted(vals)
            med = s[len(s) // 2]
            summary[side] = {
                "count": len(vals),
                "latest": round(vals[-1], 2),
                "median": round(med, 2),
                "samples": [round(v, 2) for v in vals[-20:]],
            }
    return summary


def extract_diagnostics(text: str, summary_error: str = "") -> list[dict[str, str]]:
    diags: list[dict[str, str]] = []
    seen: set[str] = set()
    if summary_error:
        clean = " ".join(summary_error.split())
        if clean:
            diags.append({"severity": "error", "message": clean[:320]})
            seen.add(clean[:120])
    for line in text.splitlines()[-250:]:
        s = line.strip()
        if not s:
            continue
        if ERROR_PATTERNS.search(s):
            key = s[:100]
            if key not in seen:
                seen.add(key)
                diags.append({"severity": "error", "message": s[:320]})
        elif WARN_PATTERNS.search(s):
            key = s[:100]
            if key not in seen:
                seen.add(key)
                diags.append({"severity": "warn", "message": s[:320]})
    return diags[-12:]


def parse_benchmark_metrics(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        bm = json.loads(path.read_text(errors="replace"))
    except Exception:
        return None

    out: dict[str, Any] = {
        "title": bm.get("title"),
        "description": bm.get("description"),
        "sections": bm.get("sections", []),
        "summary": {},
        "curves": {"prefill": [], "decode": []},
    }

    def pick_cand(vals: list[Any]) -> float | None:
        if len(vals) >= 2 and isinstance(vals[1], (int, float)):
            return float(vals[1])
        return None

    def pick_base(vals: list[Any]) -> float | None:
        nums = []
        if len(vals) >= 1 and isinstance(vals[0], (int, float)):
            nums.append(float(vals[0]))
        if len(vals) >= 3 and isinstance(vals[2], (int, float)):
            nums.append(float(vals[2]))
        return sum(nums) / len(nums) if nums else None

    for sec in bm.get("sections", []):
        stitle = str(sec.get("title") or "").lower()
        rows = sec.get("rows", [])
        if stitle == "decode":
            short_vals = []
            for r in rows:
                lbl = str(r.get("label") or "")
                vals = r.get("values", [])
                cand = pick_cand(vals)
                base = pick_base(vals)
                m = re.match(r"^([\d,]+)\s+tokens", lbl)
                toks = int(m.group(1).replace(",", "")) if m else 0
                if toks and toks < 1000 and cand is not None:
                    short_vals.append((toks, cand, base))
                if toks >= 3500 and cand is not None:
                    bucket = f"{round(toks / 1024)}K" if toks < 120000 else "128K"
                    # keep first entry per bucket
                    if not any(p["bucket"] == bucket for p in out["curves"]["decode"]):
                        out["curves"]["decode"].append({"bucket": bucket, "tokens": toks, "candidate": round(cand, 1), "baseline": round(base, 1) if base else None})
                    if 3500 <= toks <= 4500 and "decode_4k" not in out["summary"]:
                        out["summary"]["decode_4k"] = round(cand, 1)
                        if base:
                            out["summary"]["decode_4k_base"] = round(base, 1)
                    if toks >= 120000:
                        out["summary"]["decode_128k"] = round(cand, 1)
                        if base:
                            out["summary"]["decode_128k_base"] = round(base, 1)
            if short_vals:
                short_vals.sort(key=lambda x: x[0])
                out["summary"]["short_decode"] = round(short_vals[0][1], 1)
                if short_vals[0][2]:
                    out["summary"]["short_decode_base"] = round(short_vals[0][2], 1)
        elif stitle == "prefill":
            peak = None
            for r in rows:
                lbl = str(r.get("label") or "")
                vals = r.get("values", [])
                cand = pick_cand(vals)
                base = pick_base(vals)
                m = re.match(r"^([\d,]+)\s+tokens", lbl)
                toks = int(m.group(1).replace(",", "")) if m else 0
                if cand is not None:
                    if peak is None or cand > peak:
                        peak = cand
                    bucket = f"{round(toks / 1024)}K" if toks < 120000 else "128K"
                    if not any(p["bucket"] == bucket for p in out["curves"]["prefill"]):
                        out["curves"]["prefill"].append({"bucket": bucket, "tokens": toks, "candidate": round(cand, 1), "baseline": round(base, 1) if base else None})
                    if 3500 <= toks <= 4500 and "prefill_4k" not in out["summary"]:
                        out["summary"]["prefill_4k"] = round(cand, 1)
                    if toks >= 120000:
                        out["summary"]["prefill_128k"] = round(cand, 1)
                        if base:
                            out["summary"]["prefill_128k_base"] = round(base, 1)
            if peak is not None:
                out["summary"]["prefill_peak"] = round(peak, 1)
        elif "other" in stitle:
            for r in rows:
                lbl = str(r.get("label") or "").lower()
                vals = r.get("values", [])
                cand = pick_cand(vals)
                if "startup" in lbl and cand is not None:
                    out["summary"]["startup_s"] = round(cand, 2)
                elif "gpu peak" in lbl and cand is not None:
                    out["summary"]["vram_gib"] = round(cand / 1024.0, 2)
    return out


class LiveDockerPoller:
    """Background poller so docker CLI calls never slow down HTTP requests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: dict[str, Any] = {
            "updated": 0.0,
            "containers": [],
            "active_container": None,
            "container_logs": "",
            "live_prefill": None,
            "graph_splits": None,
        }
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._snapshot)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._poll_once()
            except Exception:
                pass
            self._stop.wait(2.0)

    def _poll_once(self) -> None:
        res = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}\t{{.Image}}\t{{.Status}}"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        containers = []
        active = None
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) == 3:
                    c = {"name": parts[0], "image": parts[1], "status": parts[2]}
                    containers.append(c)
                    if parts[0].startswith("autobench-") and "sensor" not in parts[0]:
                        active = c
        logs = ""
        live_prefill = None
        graph_splits = None
        if active:
            lres = subprocess.run(
                ["docker", "logs", "--tail", "120", active["name"]],
                capture_output=True,
                text=True,
                timeout=4,
            )
            logs = (lres.stdout or "") + ("\n" + lres.stderr if lres.stderr else "")
            logs = logs.strip()
            # Estimate live prefill speed from consecutive p0= + timestamp= lines
            valid: list[tuple[int, int]] = []
            for ln in (lres.stdout or "").splitlines():
                tm = TOKEN_PROGRESS_RE.search(ln)
                if tm:
                    ts_v, tok_v = int(tm.group(1)), int(tm.group(2))
                    if tok_v > 0:
                        valid.append((tok_v, ts_v))
            if valid:
                latest_tok = valid[-1][0]
                tps = None
                # Use the last ~8 samples for a responsive instantaneous prefill rate
                window = valid[-8:]
                if len(window) >= 2:
                    dt = window[-1][1] - window[0][1]
                    dn = window[-1][0] - window[0][0]
                    if dt > 0 and dn > 0:
                        tps = round(dn / dt, 1)
                live_prefill = {"tokens": latest_tok, "est_tps": tps}
            else:
                # Fallback to n_tokens from stderr if no p0 lines yet
                ntoks = [int(m.group(1)) for m in N_TOKENS_RE.finditer(logs)]
                if ntoks:
                    live_prefill = {"tokens": ntoks[-1], "est_tps": None}
            # Check startup header (stderr first, where ggml/llama prints graph splits)
            hres = subprocess.run(
                ["docker", "logs", active["name"]],
                capture_output=True,
                text=True,
                timeout=4,
            )
            head_txt = (hres.stderr or "")[:24000] + "\n" + (hres.stdout or "")[:12000]
            gm = GRAPH_SPLITS_RE.search(head_txt)
            if gm:
                graph_splits = int(gm.group(1))
        with self._lock:
            self._snapshot = {
                "updated": time.time(),
                "containers": [c for c in containers if c["name"].startswith("autobench-")],
                "active_container": active,
                "container_logs": logs,
                "live_prefill": live_prefill,
                "graph_splits": graph_splits,
            }


class MonitorStore:
    def __init__(self) -> None:
        self._cache_lock = threading.Lock()
        self._attempt_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self.docker = LiveDockerPoller()

    def _latest_attempt_dir(self, job_id: str) -> Path | None:
        jdir = RUNS_DIR / job_id
        if not jdir.exists() or not jdir.is_dir():
            return None
        attempts = [p for p in jdir.iterdir() if p.is_dir() and p.name.isdigit()]
        if not attempts:
            return None
        attempts.sort(key=lambda p: int(p.name), reverse=True)
        return attempts[0]

    def _attempt_meta(self, job_id: str, state: str) -> dict[str, Any]:
        adir = self._latest_attempt_dir(job_id)
        if not adir:
            return {
                "attempt_dir": None,
                "attempt_ts": None,
                "summary_reason": "",
                "error": "",
                "metrics_summary": {},
                "has_card": False,
                "has_report": False,
                "progress": None,
            }

        # Cache completed/failed attempts by directory mtime
        sum_file = adir / "summary.json"
        bm_file = adir / "benchmark-metrics.json"
        mtime = max(
            adir.stat().st_mtime,
            sum_file.stat().st_mtime if sum_file.exists() else 0.0,
            bm_file.stat().st_mtime if bm_file.exists() else 0.0,
        )
        key = str(adir)
        if state != "running":
            with self._cache_lock:
                cached = self._attempt_cache.get(key)
                if cached and cached[0] == mtime:
                    return cached[1]

        summary = None
        if sum_file.exists():
            try:
                summary = json.loads(sum_file.read_text(errors="replace"))
            except Exception:
                summary = None
        metrics = parse_benchmark_metrics(bm_file)
        progress = None
        prog_file = adir / "progress.json"
        if prog_file.exists():
            try:
                progress = json.loads(prog_file.read_text(errors="replace"))
            except Exception:
                pass

        detail = ""
        error = ""
        if summary:
            res = summary.get("result") or {}
            detail = str(res.get("reason") or summary.get("error") or "")
            error = str(summary.get("error") or "")
            if not error and state in ("failed", "regressed"):
                error = detail
            detail = " ".join(detail.split())
            error = " ".join(error.split())

        meta = {
            "attempt_dir": str(adir),
            "attempt_ts": int(adir.name) / 1e9 if adir.name.isdigit() else None,
            "summary_reason": detail[:280],
            "error": error[:360],
            "metrics_summary": (metrics or {}).get("summary") or {},
            "has_card": (adir / "benchmark.png").exists(),
            "has_report": (adir / "REPORT.md").exists(),
            "progress": progress,
        }
        if state != "running":
            with self._cache_lock:
                self._attempt_cache[key] = (mtime, meta)
        return meta

    def get_overview(self, limit: int = 80) -> dict[str, Any]:
        now = time.time()
        jobs_out: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        models_set: set[str] = set()
        engines_set: set[str] = set()

        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
        try:
            for st, cnt in con.execute("SELECT state, COUNT(*) FROM jobs GROUP BY state"):
                counts[st] = cnt
            rows = con.execute(
                "SELECT id, state, updated, payload FROM jobs ORDER BY "
                "CASE state WHEN 'running' THEN 0 WHEN 'queued' THEN 1 ELSE 2 END, updated DESC LIMIT ?",
                (limit,),
            ).fetchall()
        finally:
            con.close()

        active_run = None
        error_alerts: list[dict[str, Any]] = []

        for job_id, state, updated, payload_raw in rows:
            try:
                payload = json.loads(payload_raw)
            except Exception:
                payload = {}
            src = short_source(str(payload.get("source") or "?"))
            rel = str((payload.get("release") or {}).get("label") or "?")
            profile = payload.get("profile") or {}
            meta = self._attempt_meta(job_id, state)
            adir = Path(meta["attempt_dir"]) if meta["attempt_dir"] else None
            model = extract_model_name(profile, adir)
            has_tuning = bool(profile.get("tuning_sweep"))

            models_set.add(model)
            engines_set.add(src)

            item: dict[str, Any] = {
                "id": job_id,
                "short_id": job_id[:8],
                "state": state,
                "updated": updated,
                "age_s": max(0, int(now - float(updated or now))),
                "engine": src,
                "release": rel,
                "model": model,
                "workload": str(profile.get("workload") or ""),
                "has_tuning": has_tuning,
                "detail": meta["summary_reason"],
                "error": meta["error"],
                "metrics": meta["metrics_summary"],
                "has_card": meta["has_card"],
                "has_report": meta["has_report"],
                "progress": meta["progress"],
            }
            jobs_out.append(item)

            if state == "running" and active_run is None:
                active_run = self._build_active_telemetry(item, adir)

            if state in ("failed", "regressed") and len(error_alerts) < 8:
                error_alerts.append({
                    "id": job_id,
                    "short_id": job_id[:8],
                    "state": state,
                    "engine": src,
                    "release": rel,
                    "model": model,
                    "age_s": item["age_s"],
                    "message": meta["error"] or meta["summary_reason"] or f"{state} (inspect logs)",
                })

        # Build leaderboard comparison rows (latest completed per model+engine+release with metrics)
        leaderboard_rows = []
        lb_path = STATE_DIR / "leaderboard.json"
        if lb_path.exists():
            try:
                leaderboard_rows = json.loads(lb_path.read_text(errors="replace"))
            except Exception:
                pass

        return {
            "ts": now,
            "counts": counts,
            "models": sorted(models_set),
            "engines": sorted(engines_set),
            "active_run": active_run,
            "error_alerts": error_alerts,
            "jobs": jobs_out,
            "leaderboard": leaderboard_rows,
            "docker": {
                "containers": self.docker.snapshot().get("containers", []),
                "active_container": self.docker.snapshot().get("active_container"),
                "live_prefill": self.docker.snapshot().get("live_prefill"),
                "graph_splits": self.docker.snapshot().get("graph_splits"),
            },
        }

    def _build_active_telemetry(self, item: dict[str, Any], adir: Path | None) -> dict[str, Any]:
        dock = self.docker.snapshot()
        worker_tail = read_tail_text(adir / "worker.log", max_bytes=131072, max_lines=160) if adir else ""
        samples = parse_worker_samples(worker_tail)
        mem = read_memory_tail(adir / "memory.jsonl", max_points=90) if adir else {"points": [], "latest": None, "peak_gib": None}

        # Checkpoints progress
        checkpoints: list[str] = []
        cp_file = adir / "probe-checkpoints.json" if adir else None
        if cp_file and cp_file.exists():
            try:
                cp = json.loads(cp_file.read_text(errors="replace"))
                recs = cp.get("records")
                if isinstance(recs, dict):
                    checkpoints = list(recs.keys())
            except Exception:
                pass

        # Estimate total checkpoints (3 sides * 8 probes = 24 typical for 6 prefill lengths + ttft + decode)
        total_expected = 24
        completed_cp = len(checkpoints)
        pct = min(98, int((completed_cp / total_expected) * 100)) if completed_cp else 5

        diags = extract_diagnostics(worker_tail + "\n" + (dock.get("container_logs") or ""))
        if dock.get("graph_splits") and dock["graph_splits"] > 2:
            diags.insert(0, {
                "severity": "warn",
                "message": f"ROCm graph splits = {dock['graph_splits']} (CPU/GPU bouncing mid-graph — expect slow prefill)",
            })

        return {
            **item,
            "elapsed_s": max(0, int(time.time() - float(item["updated"] or time.time()))),
            "checkpoints": checkpoints,
            "checkpoints_done": completed_cp,
            "checkpoints_total": total_expected,
            "progress_pct": pct,
            "live_samples": samples,
            "live_prefill": dock.get("live_prefill"),
            "graph_splits": dock.get("graph_splits"),
            "memory": mem,
            "worker_log": worker_tail,
            "container_log": dock.get("container_logs") or "",
            "active_container": dock.get("active_container"),
            "diagnostics": diags,
        }

    def get_job_detail(self, job_id: str) -> dict[str, Any] | None:
        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
        try:
            row = con.execute(
                "SELECT id, state, updated, payload FROM jobs WHERE id = ? OR id LIKE ? LIMIT 1",
                (job_id, f"{job_id}%"),
            ).fetchone()
        finally:
            con.close()
        if not row:
            return None

        full_id, state, updated, payload_raw = row
        payload = json.loads(payload_raw)
        profile = payload.get("profile") or {}
        meta = self._attempt_meta(full_id, state)
        adir = Path(meta["attempt_dir"]) if meta["attempt_dir"] else None

        bm = parse_benchmark_metrics(adir / "benchmark-metrics.json") if adir else None
        worker_log = read_tail_text(adir / "worker.log", max_bytes=262144, max_lines=500) if adir else ""
        mem = read_memory_tail(adir / "memory.jsonl", max_points=120) if adir else {"points": [], "latest": None, "peak_gib": None}
        report_md = ""
        if adir and (adir / "REPORT.md").exists():
            report_md = (adir / "REPORT.md").read_text(errors="replace")[:32000]

        # Collect available log files
        logs: dict[str, str] = {"worker.log": worker_log}
        if state == "running":
            dock = self.docker.snapshot()
            if dock.get("container_logs"):
                logs["live-container"] = dock["container_logs"]
        if adir:
            for p in sorted(adir.glob("server-*.log")):
                logs[p.name] = read_tail_text(p, max_bytes=131072, max_lines=300)
            stderr_p = adir / "sensor.stderr"
            if stderr_p.exists() and stderr_p.stat().st_size > 0:
                logs["sensor.stderr"] = read_tail_text(stderr_p, max_bytes=65536, max_lines=150)

        combined_for_diag = worker_log + "\n" + logs.get("live-container", "") + "\n" + logs.get("sensor.stderr", "")
        diags = extract_diagnostics(combined_for_diag, meta["error"])

        attempts_count = 0
        jdir = RUNS_DIR / full_id
        if jdir.exists():
            attempts_count = sum(1 for p in jdir.iterdir() if p.is_dir() and p.name.isdigit())

        return {
            "id": full_id,
            "short_id": full_id[:8],
            "state": state,
            "updated": updated,
            "age_s": max(0, int(time.time() - float(updated or time.time()))),
            "engine": short_source(str(payload.get("source") or "?")),
            "release": str((payload.get("release") or {}).get("label") or "?"),
            "release_url": (payload.get("release") or {}).get("url"),
            "model": extract_model_name(profile, adir),
            "workload": str(profile.get("workload") or ""),
            "flags": profile.get("default_engine_flags") or [],
            "tuning_sweep": profile.get("tuning_sweep") or [],
            "context_size": profile.get("context_size"),
            "attempt_dir": str(adir) if adir else None,
            "attempts_count": attempts_count,
            "detail": meta["summary_reason"],
            "error": meta["error"],
            "has_card": meta["has_card"],
            "metrics": bm,
            "live_samples": parse_worker_samples(worker_log),
            "memory": mem,
            "report_md": report_md,
            "logs": logs,
            "diagnostics": diags,
        }

    def get_card_png(self, job_id: str) -> bytes | None:
        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=5)
        try:
            row = con.execute("SELECT id FROM jobs WHERE id = ? OR id LIKE ? LIMIT 1", (job_id, f"{job_id}%")).fetchone()
        finally:
            con.close()
        if not row:
            return None
        adir = self._latest_attempt_dir(row[0])
        if not adir:
            return None
        png = adir / "benchmark.png"
        return png.read_bytes() if png.exists() else None


STORE = MonitorStore()


class MonitorHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, separators=(",", ":")).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        try:
            self._handle_get()
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _handle_get(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if not UI_PATH.exists():
                self._send(HTTPStatus.NOT_FOUND, b"monitor_ui.html missing", "text/plain")
                return
            self._send(HTTPStatus.OK, UI_PATH.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/overview":
            limit = int((qs.get("limit") or ["90"])[0])
            limit = max(10, min(250, limit))
            self._send_json(HTTPStatus.OK, STORE.get_overview(limit=limit))
            return

        m = re.match(r"^/api/job/([a-f0-9]{8,64})$", path)
        if m:
            detail = STORE.get_job_detail(m.group(1))
            if not detail:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                return
            self._send_json(HTTPStatus.OK, detail)
            return

        m_png = re.match(r"^/api/job/([a-f0-9]{8,64})/card\.png$", path)
        if m_png:
            data = STORE.get_card_png(m_png.group(1))
            if not data:
                self._send(HTTPStatus.NOT_FOUND, b"No card", "text/plain")
                return
            self._send(HTTPStatus.OK, data, "image/png")
            return

        if path == "/health":
            self._send_json(HTTPStatus.OK, {"ok": True, "ts": time.time()})
            return

        self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        m = re.match(r"^/api/job/([a-f0-9]{8,64})/(retry|cancel)$", parsed.path)
        if not m:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown action"})
            return
        job_id, action = m.group(1), m.group(2)
        if not JOB_ID_RE.match(job_id):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid job ID"})
            return
        try:
            res = subprocess.run(
                ["/usr/bin/python3", str(ROOT / "autobench.py"), action, job_id],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self._send_json(
                HTTPStatus.OK if res.returncode == 0 else HTTPStatus.BAD_REQUEST,
                {"ok": res.returncode == 0, "stdout": res.stdout.strip(), "stderr": res.stderr.strip()},
            )
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def main() -> None:
    ap = argparse.ArgumentParser(description="Autobench Live Monitor server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), MonitorHandler)
    print(f"Autobench Live Monitor listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
