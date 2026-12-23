#!/usr/bin/env python3
"""Aggregate completed Autobench runs into a persistent Hardware x Model x Engine leaderboard."""

from __future__ import annotations

import argparse
import hashlib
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
    if out['startup_s'] is None and (st := secs.get('startup')):
        rows = st.get('rows', [])
        if rows:
            out['startup_s'] = cand(rows[0].get('values', []))
    if out['gpu_peak_mib'] is None and (vm := secs.get('vram peak mib')):
        rows = vm.get('rows', [])
        if rows:
            out['gpu_peak_mib'] = cand(rows[0].get('values', []))

    # Supplement from result.json / summary.json metrics when cards are split per context bucket.
    res_path = run_dir / 'result.json'
    if res_path.is_file():
        try:
            rmetrics = json.loads(res_path.read_text()).get('metrics') or {}
        except Exception:
            rmetrics = {}
        pp_vals = [out['prefill_peak']] if out['prefill_peak'] is not None else []
        for lbl, pair in rmetrics.items():
            if not isinstance(pair, dict):
                continue
            val = _num(pair.get('matched'))
            if val is None:
                val = _num(pair.get('baseline'))
            if val is None:
                continue
            low = lbl.lower()
            if low == 'panel decode':
                out['short_decode'] = val
            elif low == 'panel startup' and out['startup_s'] is None:
                out['startup_s'] = val
            elif low == 'panel vram_peak_mib' and out['gpu_peak_mib'] is None:
                out['gpu_peak_mib'] = val
            elif 'decode' in low:
                n = _parse_label_tokens(lbl)
                if n is not None and 3800 <= n <= 4300 and out['decode_4k'] is None:
                    out['decode_4k'] = val
            elif 'prefill' in low:
                pp_vals.append(val)
                n = _parse_label_tokens(lbl)
                if n is not None:
                    if 3800 <= n <= 4300 and out['prefill_4k'] is None:
                        out['prefill_4k'] = val
                    elif n >= 120000 and out['prefill_128k'] is None:
                        out['prefill_128k'] = val
        if pp_vals:
            out['prefill_peak'] = max(pp_vals)
    return out


def _extract_contract_metadata(run_dir: Path, job: dict, summary: dict, result: dict) -> dict:
    profile = job.get('profile') or {}
    env = summary.get('environment') or {}
    cfg = (result.get('config') or {}).get('effective') or {}
    recipe_path = run_dir / 'recipe.json'
    recipe = {}
    if recipe_path.is_file():
        try:
            recipe = json.loads(recipe_path.read_text())
        except Exception:
            recipe = {}
    if not cfg:
        cfg = (recipe.get('config') or {}).get('effective') or {}
    if not env:
        env = recipe.get('environment') or {}

    allocated_ctx = cfg.get('n_ctx') or profile.get('context_size')
    kv_k = cfg.get('type_k') or profile.get('kv_encoding') or profile.get('kv_cache_type')
    kv_v = cfg.get('type_v') or kv_k
    kv_encoding = kv_k if (not kv_v or kv_k == kv_v) else f'{kv_k}/{kv_v}'
    os_driver_abi = (
        result.get('os_driver_abi')
        or profile.get('os_driver_abi')
        or env.get('platform_kind')
        or 'unknown'
    )
    spec_mode = cfg.get('spec_type') or profile.get('spec_mode') or 'unknown'
    flash_attn = cfg.get('flash_attn') or profile.get('flash_attn')
    residency_class = result.get('residency_class') or 'unverified'
    quality_status = result.get('quality_status') or 'unverified'
    ranked_experiment_id = result.get('ranked_experiment_id') or profile.get('ranked_experiment_id')
    comparison_design = result.get('comparison_design') or (
        'ranked_head_to_head' if ranked_experiment_id else 'descriptive_snapshot'
    )
    samples = result.get('samples') or []
    cand_samples = [s for s in samples if s.get('arm') == 'candidate']
    n_launches = len({s.get('launch') for s in cand_samples if s.get('launch') is not None}) or None
    n_samples = len(cand_samples) or None

    contract_hash = result.get('comparison_contract_hash')
    if not contract_hash:
        gpu_env = env.get('gpu') or {}
        contract_payload = {
            'suite_revision': profile.get('suite_revision'),
            'track_id': profile.get('track_id'),
            'os_driver_abi': os_driver_abi,
            'gpu_driver_version': gpu_env.get('driver_version'),
            'allocated_ctx': allocated_ctx,
            'kv_encoding': kv_encoding,
            'flash_attn': flash_attn,
            'spec_mode': spec_mode,
            'residency_class': residency_class,
        }
        contract_hash = hashlib.sha256(json.dumps(contract_payload, sort_keys=True).encode()).hexdigest()[:16]

    return {
        'profile_id': profile.get('profile_id'),
        'allocated_ctx': allocated_ctx,
        'kv_encoding': kv_encoding,
        'flash_attn': flash_attn,
        'os_driver_abi': os_driver_abi,
        'spec_mode': spec_mode,
        'residency_class': residency_class,
        'quality_status': quality_status,
        'comparison_design': comparison_design,
        'ranked_experiment_id': ranked_experiment_id,
        'comparison_contract_hash': contract_hash,
        'n_launches': n_launches,
        'n_samples': n_samples,
    }


def collect(runs_root: Path) -> list[dict]:
    latest: dict[tuple, dict] = {}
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
        if verdict not in ('improved', 'regressed', 'inconclusive', 'faster', 'slower', 'no_change'):
            continue
        metrics = _extract_metrics(run_dir)
        if not any(metrics.get(k) is not None for k in ('short_decode', 'prefill_peak', 'decode_4k')):
            continue
        profile = job.get('profile') or {}
        fixture = str(profile.get('fixture') or profile.get('model_file') or 'unknown')
        model = Path(fixture).name
        source = str(job.get('source') or 'unknown').removeprefix('github.com/')
        rel = job.get('release') or {}
        release = str(rel.get('label') or 'unknown')
        engine_revision = str(rel.get('revision') or release)
        host = summary.get('host') or {}
        gpu = str((summary.get('environment') or {}).get('gpu', {}).get('name') or host.get('gpu') or host.get('hostname') or 'local-gpu')
        meta = _extract_contract_metadata(run_dir, job, summary, result)

        pid = meta['profile_id']
        if not pid:
            cmd_hash = hashlib.sha256(json.dumps(profile.get('command') or [], sort_keys=True).encode()).hexdigest()[:8]
            pid = f"legacy:{source}:{model}:{meta['allocated_ctx']}:{cmd_hash}"
        if meta['ranked_experiment_id']:
            key = (meta['ranked_experiment_id'], gpu, pid, meta['comparison_contract_hash'], engine_revision)
        else:
            key = (gpu, pid, meta['comparison_contract_hash'], engine_revision)

        mtime = summary_path.stat().st_mtime
        if key not in latest or mtime > latest[key]['_mtime']:
            latest[key] = {
                'gpu': gpu,
                'model': model,
                'engine': source,
                'release': release,
                'engine_revision': engine_revision,
                'verdict': verdict,
                'elapsed_s': _num(summary.get('elapsed_seconds')),
                'report': str(run_dir / 'REPORT.md'),
                **meta,
                'resolved_profile_id': pid,
                **metrics,
                '_mtime': mtime,
            }
    rows = list(latest.values())
    for r in rows:
        r.pop('_mtime', None)
    rows.sort(key=lambda r: (r['model'], -(r['decode_4k'] or r['short_decode'] or 0.0), -(r['prefill_peak'] or 0.0)))
    return rows


def collect_arenas(arenas_root: Path) -> list[dict]:
    """Collect same-session counterbalanced cross-engine arena results."""
    if not arenas_root.is_dir():
        return []
    experiments: list[dict] = []
    for path in sorted(arenas_root.glob('*/arena-result.json')):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if isinstance(data, dict) and data.get('ranked_experiment_id') and data.get('arms'):
            data = dict(data)
            data.setdefault('report', str(path.with_name('REPORT.md')))
            experiments.append(data)
    experiments.sort(key=lambda e: str(e.get('completed_at') or e.get('started_at') or ''), reverse=True)
    return experiments


def _is_calibration_row(row: dict) -> bool:
    rel = str(row.get('release') or '')
    return rel.startswith('calibrate-') or bool(row.get('calibrate'))


def render_markdown(
    rows: list[dict],
    *,
    arenas: list[dict] | None = None,
    noise_registry: dict | None = None,
) -> str:
    release_rows = [r for r in rows if not _is_calibration_row(r)]
    cal_rows = [r for r in rows if _is_calibration_row(r)]
    arena_list = list(arenas or [])

    lines = [
        '# Autobench Leaderboard',
        '',
        (
            f'Aggregated from **{len(release_rows)}** release runs, '
            f'**{len(arena_list)}** ranked cross-engine arena session(s), and '
            f'**{len(cal_rows)}** A/A calibration baseline(s).'
        ),
        '',
    ]

    def fmt(v, spec):
        return format(v, spec) if v is not None else '—'

    if arena_list:
        lines.append('## Ranked Arena (Same-Session Counterbalanced Comparisons)')
        lines.append('')
        for exp in arena_list:
            exp_id = exp.get('ranked_experiment_id', 'unknown')
            track = exp.get('track_id', 'custom')
            model = exp.get('model', 'unknown')
            ctx = exp.get('allocated_ctx')
            ctx_lbl = f'{int(ctx) // 1024}K' if isinstance(ctx, int) and ctx >= 1024 else str(ctx or '—')
            tier = exp.get('tier', 'full')
            lines.append(f'### `{track}` — `{model}` ({ctx_lbl}, tier `{tier}`, `{exp_id}`)')
            lines.append('')
            lines.append('| Rank | Engine / Profile | KV | ABI | Residency | Status | 4K PP | 32K PP | 4K Dec | 32K Dec | Peak VRAM | n |')
            lines.append('|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|')
            arms = sorted(
                exp.get('arms', []),
                key=lambda a: (
                    0 if a.get('status') == 'qualified' else (1 if str(a.get('status', '')).startswith('qualified') else 2),
                    -(a.get('prefill_32k') or a.get('prefill_4k') or 0.0),
                ),
            )
            strict_rank = 0
            for arm in arms:
                strict_ok = arm.get('status') == 'qualified' and arm.get('cohort_kind', 'strict_same_artifact') == 'strict_same_artifact'
                if strict_ok:
                    strict_rank += 1
                    rk = str(strict_rank)
                else:
                    rk = '—'
                vram = f"{arm['gpu_peak_mib'] / 1024:.2f} GiB" if arm.get('gpu_peak_mib') is not None else '—'
                lines.append(
                    f"| {rk} | `{arm.get('profile_id') or arm.get('engine')}` | `{arm.get('kv_encoding') or '—'}` | "
                    f"`{arm.get('os_driver_abi') or '—'}` | `{arm.get('residency_class') or 'unverified'}` | "
                    f"**{arm.get('status') or 'unknown'}** | {fmt(arm.get('prefill_4k'), ',.0f')} | "
                    f"{fmt(arm.get('prefill_32k'), ',.0f')} | {fmt(arm.get('decode_4k'), '.1f')} | "
                    f"{fmt(arm.get('decode_32k'), '.1f')} | {vram} | {arm.get('n_reps') or '—'} |"
                )
            lines.append('')

    lines.append('## Release Tracker (Within-Engine A/B History)')
    lines.append('')
    by_model: dict[str, list[dict]] = {}
    for r in release_rows:
        by_model.setdefault(r['model'], []).append(r)

    for model, mrows in by_model.items():
        lines.append(f'### `{model}`')
        lines.append('')
        lines.append('| Engine | Release | Ctx | KV | ABI | Verdict | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |')
        lines.append('|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|')
        for r in mrows:
            vram = f"{r['gpu_peak_mib'] / 1024:.2f} GiB" if r['gpu_peak_mib'] is not None else '—'
            ctx_lbl = f"{int(r['allocated_ctx']) // 1024}K" if isinstance(r.get('allocated_ctx'), int) and r['allocated_ctx'] >= 1024 else str(r.get('allocated_ctx') or '—')
            kv_lbl = str(r.get('kv_encoding') or '—')
            abi_lbl = str(r.get('os_driver_abi') or '—')
            lines.append(
                f"| `{r['engine']}` | `{r['release']}` | {ctx_lbl} | `{kv_lbl}` | `{abi_lbl}` | **{r['verdict']}** | "
                f"{fmt(r['short_decode'], '.1f')} | {fmt(r['decode_4k'], '.1f')} | "
                f"{fmt(r['prefill_peak'], ',.0f')} | {fmt(r['prefill_128k'], ',.0f')} | "
                f"{fmt(r['startup_s'], '.2f')}s | {vram} |"
            )
        lines.append('')

    if cal_rows or noise_registry:
        lines.append('## Calibration & Noise Floor (A/A Baselines)')
        lines.append('')
        if noise_registry:
            entries = noise_registry.get('entries', noise_registry)
            lines.append(f'Active contract-namespaced noise-registry entries: **{len(entries)}**.')
            lines.append('')
        if cal_rows:
            lines.append('| Profile | Model | Ctx | KV | ABI | Short Dec | 4K Dec | Peak PP | 128K PP | Startup | Peak VRAM |')
            lines.append('|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|')
            for r in cal_rows:
                vram = f"{r['gpu_peak_mib'] / 1024:.2f} GiB" if r['gpu_peak_mib'] is not None else '—'
                ctx_lbl = f"{int(r['allocated_ctx']) // 1024}K" if isinstance(r.get('allocated_ctx'), int) and r['allocated_ctx'] >= 1024 else str(r.get('allocated_ctx') or '—')
                pid = r.get('profile_id') or r.get('release')
                lines.append(
                    f"| `{pid}` | `{r['model']}` | {ctx_lbl} | `{r.get('kv_encoding') or '—'}` | `{r.get('os_driver_abi') or '—'}` | "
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
    parser.add_argument('--arenas', type=Path, default=root / '.autobench' / 'arenas')
    parser.add_argument('--noise-registry', type=Path, default=root / '.autobench' / 'noise-registry.json')
    parser.add_argument('--json-out', type=Path, default=root / '.autobench' / 'leaderboard.json')
    parser.add_argument('--md-out', type=Path, default=root / 'LEADERBOARD.md')
    args = parser.parse_args()

    rows = collect(args.runs)
    arenas = collect_arenas(args.arenas)
    reg = None
    if args.noise_registry.is_file():
        try:
            reg = json.loads(args.noise_registry.read_text())
        except Exception:
            reg = None
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({'runs': rows, 'arenas': arenas}, indent=2) + '\n')
    args.md_out.write_text(render_markdown(rows, arenas=arenas, noise_registry=reg))
    print(f'Wrote {len(rows)} run entries and {len(arenas)} arena session(s) -> {args.json_out} and {args.md_out}')


if __name__ == '__main__':
    main()
