#!/usr/bin/env python3
"""Aggregate completed Autobench runs into a persistent Hardware x Model x Engine leaderboard."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re


def _num(val) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return None


def _parse_label_tokens(label: str) -> int | None:
    if m := re.search(r'(\d+)\s*[kK]\b', label):
        return int(m.group(1)) * 1024
    digits = ''.join(c for c in label if c.isdigit())
    return int(digits) if digits else None


def _extract_metrics(run_dir: Path) -> dict:
    bm_path = run_dir / 'benchmark-metrics.json'
    if not bm_path.is_file():
        return {}
    bm = json.loads(bm_path.read_text())
    secs = {s.get('title', '').lower(): s for s in bm.get('sections', [])}

    def cand(vals):
        return _num(vals[1]) if len(vals) >= 2 else (_num(vals[0]) if vals else None)

    out: dict[str, float | None] = {
        'short_decode': None,
        'decode_4k': None,
        'prefill_4k': None,
        'prefill_peak': None,
        'prefill_128k': None,
        'startup_s': None,
        'gpu_peak_mib': None,
    }
    if tg := secs.get('decode'):
        rows = tg.get('rows', [])
        if rows:
            out['short_decode'] = cand(rows[0].get('values', []))
        for r in rows:
            n = _parse_label_tokens(r.get('label', ''))
            if n is not None and 3800 <= n <= 4300:
                out['decode_4k'] = cand(r.get('values', []))
                break
    if pp := secs.get('prefill'):
        vals = []
        for r in pp.get('rows', []):
            v = cand(r.get('values', []))
            if v is not None:
                vals.append(v)
            n = _parse_label_tokens(r.get('label', ''))
            if n is not None:
                if 3800 <= n <= 4300 and out['prefill_4k'] is None:
                    out['prefill_4k'] = v
                elif n >= 120000 and out['prefill_128k'] is None:
                    out['prefill_128k'] = v
        if vals:
            out['prefill_peak'] = max(vals)
    if oth := secs.get('other measurements'):
        for r in oth.get('rows', []):
            lbl = r.get('label', '').lower()
            if 'startup' in lbl:
                out['startup_s'] = cand(r.get('values', []))
            elif 'gpu peak' in lbl or 'vram' in lbl:
                out['gpu_peak_mib'] = cand(r.get('values', []))
    return out


def collect(runs_root: Path) -> list[dict]:
    latest: dict[tuple[str, str, str, str], dict] = {}
    for summary_path in sorted(runs_root.glob('*/*/summary.json')):
        run_dir = summary_path.parent
        job_path = run_dir / 'job.json'
        if not job_path.is_file():
            continue
        try:
            summary = json.loads(summary_path.read_text())
            job = json.loads(job_path.read_text())
        except Exception:
            continue
        result = summary.get('result') or {}
        verdict = result.get('verdict') or summary.get('status')
        if verdict not in ('improved', 'regressed', 'inconclusive'):
            continue
        metrics = _extract_metrics(run_dir)
        if not any(metrics.get(k) is not None for k in ('short_decode', 'prefill_peak', 'decode_4k')):
            continue
        profile = job.get('profile') or {}
        fixture = str(profile.get('fixture') or profile.get('model_file') or 'unknown')
        model = Path(fixture).name
        source = str(job.get('source') or 'unknown').removeprefix('github.com/')
        release = str((job.get('release') or {}).get('label') or 'unknown')
        host = summary.get('host') or {}
        gpu = str(host.get('gpu') or host.get('hostname') or 'local-gpu')
        key = (gpu, model, source, release)
        mtime = summary_path.stat().st_mtime
        if key not in latest or mtime > latest[key]['_mtime']:
            latest[key] = {
                'gpu': gpu,
                'model': model,
                'engine': source,
                'release': release,
                'verdict': verdict,
                'elapsed_s': _num(summary.get('elapsed_seconds')),
                'report': str(run_dir / 'REPORT.md'),
                **metrics,
                '_mtime': mtime,
            }
    rows = list(latest.values())
    for r in rows:
        r.pop('_mtime', None)
    rows.sort(key=lambda r: (r['model'], -(r['decode_4k'] or r['short_decode'] or 0.0), -(r['prefill_peak'] or 0.0)))
    return rows


def render_markdown(rows: list[dict]) -> str:
    lines = [
        '# Autobench Leaderboard',
        '',
        f'Aggregated from **{len(rows)}** completed hardware × model × engine runs.',
        '',
    ]
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r['model'], []).append(r)

    def fmt(v, spec):
        return format(v, spec) if v is not None else '—'

    for model, mrows in by_model.items():
        lines.append(f'## `{model}`')
        lines.append('')
        lines.append('| Engine | Release | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |')
        lines.append('|---|---|---|---:|---:|---:|---:|---:|---:|')
        for r in mrows:
            vram = f"{r['gpu_peak_mib'] / 1024:.2f} GiB" if r['gpu_peak_mib'] is not None else '—'
            lines.append(
                f"| `{r['engine']}` | `{r['release']}` | **{r['verdict']}** | "
                f"{fmt(r['short_decode'], '.1f')} | {fmt(r['decode_4k'], '.1f')} | "
                f"{fmt(r['prefill_peak'], ',.0f')} | {fmt(r['prefill_128k'], ',.0f')} | "
                f"{fmt(r['startup_s'], '.2f')}s | {vram} |"
            )
        lines.append('')
    return '\n'.join(lines)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=root / '.autobench' / 'runs')
    parser.add_argument('--json-out', type=Path, default=root / '.autobench' / 'leaderboard.json')
    parser.add_argument('--md-out', type=Path, default=root / 'LEADERBOARD.md')
    args = parser.parse_args()

    rows = collect(args.runs)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2) + '\n')
    args.md_out.write_text(render_markdown(rows))
    print(f'Wrote {len(rows)} entries -> {args.json_out} and {args.md_out}')


if __name__ == '__main__':
    main()
