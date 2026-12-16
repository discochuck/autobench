"""Verdict-first reporting: Markdown, stdlib SVG charts, and single-file zero-JS HTML with honesty checks."""

from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path
from typing import Any

BG = '#0b101a'
PANEL = '#121b2a'
EDGE = '#283347'
INK = '#f5f7fc'
MUTED = '#abb9d0'
RULE = '#2a3547'
GREEN = '#6ee7b7'
RED = '#fca5a5'
AMBER = '#fcd34d'
BLUE = '#93c5fd'
LAUNCH_COLORS = ('#93c5fd', '#fcd34d', '#6ee7b7', '#d8b4fe', '#fda4af', '#67e8f9')


class HonestyViolationError(ValueError):
    """Raised when a report attempts to violate reporting honesty rules (Part 6.5)."""


def validate_honesty(recipe: dict[str, Any]) -> None:
    """Enforce Part 6.5 honesty rules before rendering."""
    if not recipe.get('environment'):
        raise HonestyViolationError('Environment block is required on every report')
    verdict = recipe.get('verdict')
    v_str = verdict.get('overall') if isinstance(verdict, dict) else str(verdict or '')
    summary = recipe.get('summary') or []
    cfg = recipe.get('config') or {}

    if cfg.get('effective_match') is False and v_str != 'blocked':
        raise HonestyViolationError('Mismatched effective config must produce verdict="blocked"')

    for row in summary:
        if row.get('ratio') is not None:
            if 'status' not in row:
                raise HonestyViolationError(f'Summary row {row.get("metric")} missing status')
            b = row.get('baseline') or {}
            c = row.get('candidate') or {}
            if b.get('n_launches') is None or c.get('n_launches') is None:
                raise HonestyViolationError(f'Summary row {row.get("metric")} missing n_launches')
            if row.get('status') == 'no_change' and not row.get('mde'):
                raise HonestyViolationError(f'no_change row {row.get("metric")} must include MDE')
            if row.get('status') in ('faster', 'slower', 'no_change') and (
                row.get('ci_low') is None or row.get('ci_high') is None
            ):
                raise HonestyViolationError(f'Delta row {row.get("metric")} missing CI bounds')


def _headline(recipe: dict[str, Any]) -> tuple[str, str]:
    verdict = recipe.get('verdict')
    v_str = verdict.get('overall') if isinstance(verdict, dict) else str(verdict or 'inconclusive')
    mde_note = verdict.get('mde_note', '') if isinstance(verdict, dict) else ''
    cfg = recipe.get('config') or {}
    if cfg.get('effective_match') is False or v_str == 'blocked':
        return 'BLOCKED (CONFIG MISMATCH)', RED
    if v_str == 'invalid' or (recipe.get('contention') or {}).get('invalid'):
        return ('INVALID (CONTENTION)' if (recipe.get('contention') or {}).get('invalid') else 'INVALID'), RED
    if v_str in ('slower', 'regressed'):
        return 'SLOWER', RED
    if v_str in ('faster', 'improved'):
        return 'FASTER', GREEN
    if v_str == 'no_change':
        suffix = f' ({mde_note})' if mde_note else ''
        return f'NO SIGNIFICANT CHANGE{suffix}', BLUE
    return 'INCONCLUSIVE', AMBER


def render_forest_svg(summary: list[dict[str, Any]], *, width: int = 920) -> str:
    """Log-scale ratio forest plot with shaded +-delta equivalence band, 95% CIs, n, and MDE."""
    if not summary:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="72">'
            f'<rect width="100%" height="100%" fill="{PANEL}" rx="10"/>'
            f'<text x="20" y="42" fill="{MUTED}" font-family="sans-serif" font-size="14">'
            'No calibrated summary rows available for forest plot.</text></svg>'
        )
    # Order by primary first, then metric & length (NEVER sorted by effect size)
    ordered = sorted(
        summary,
        key=lambda r: (0 if r.get('primary') else 1, str(r.get('metric', '')), r.get('length') or 0),
    )
    row_h = 34
    top_pad = 58
    bot_pad = 36
    height = top_pad + len(ordered) * row_h + bot_pad
    left_w = 240
    right_w = 240
    plot_x = left_w
    plot_w = width - left_w - right_w

    # Log ratio domain symmetric around 0 (ratio=1.0)
    vals = []
    for r in ordered:
        for k in ('ratio', 'ci_low', 'ci_high'):
            v = r.get(k)
            if isinstance(v, (int, float)) and v > 0 and math.isfinite(v):
                vals.append(abs(math.log(v)))
    max_log = max([0.12, *vals]) * 1.15

    def x_of(ratio: float) -> float:
        lr = max(-max_log, min(max_log, math.log(max(ratio, 1e-6))))
        return plot_x + (lr + max_log) / (2.0 * max_log) * plot_w

    els: list[str] = [
        f'<rect width="100%" height="100%" fill="{PANEL}" rx="12" stroke="{EDGE}"/>',
        f'<text x="18" y="28" fill="{INK}" font-size="16" font-weight="700">Key Deltas (log ratio, 95% CI, +-delta band)</text>',
        f'<text x="18" y="46" fill="{MUTED}" font-size="12">Primary metrics above divider · ordered by metric/context, not effect size</text>',
    ]
    # Shaded +-3% default reference band and unity line
    x_lo3 = x_of(0.97)
    x_hi3 = x_of(1.03)
    x_one = x_of(1.0)
    els.append(f'<rect x="{x_lo3:.1f}" y="{top_pad - 6}" width="{x_hi3 - x_lo3:.1f}" height="{len(ordered) * row_h + 6}" fill="#1e293b" opacity="0.8"/>')
    els.append(f'<line x1="{x_one:.1f}" y1="{top_pad - 8}" x2="{x_one:.1f}" y2="{height - bot_pad}" stroke="{MUTED}" stroke-dasharray="4 3"/>')

    seen_secondary = False
    for idx, row in enumerate(ordered):
        y = top_pad + idx * row_h + row_h * 0.5
        if not row.get('primary') and not seen_secondary and idx > 0:
            seen_secondary = True
            div_y = top_pad + idx * row_h
            els.append(f'<line x1="16" y1="{div_y:.1f}" x2="{width - 16}" y2="{div_y:.1f}" stroke="{RULE}" stroke-dasharray="3 3"/>')
        lbl = f"{row['metric']}@{row['length'] // 1024}K" if (row.get('length') and row['length'] >= 1024) else (
            f"{row['metric']}@{row['length']}" if row.get('length') else str(row['metric'])
        )
        st = row.get('status', 'inconclusive')
        col = GREEN if st == 'faster' else (RED if st == 'slower' else (BLUE if st == 'no_change' else AMBER))
        els.append(f'<text x="18" y="{y + 4:.1f}" fill="{INK if row.get("primary") else MUTED}" font-size="13" font-weight="{700 if row.get("primary") else 400}">{escape(lbl)}</text>')

        ratio = row.get('ratio')
        ci_l, ci_h = row.get('ci_low'), row.get('ci_high')
        if isinstance(ci_l, (int, float)) and isinstance(ci_h, (int, float)) and ci_l > 0 and ci_h > 0:
            xl, xh = x_of(ci_l), x_of(ci_h)
            els.append(f'<line x1="{xl:.1f}" y1="{y:.1f}" x2="{xh:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2.5"/>')
            els.append(f'<line x1="{xl:.1f}" y1="{y - 5:.1f}" x2="{xl:.1f}" y2="{y + 5:.1f}" stroke="{col}" stroke-width="2"/>')
            els.append(f'<line x1="{xh:.1f}" y1="{y - 5:.1f}" x2="{xh:.1f}" y2="{y + 5:.1f}" stroke="{col}" stroke-width="2"/>')
        if isinstance(ratio, (int, float)) and ratio > 0:
            xr = x_of(ratio)
            els.append(f'<circle cx="{xr:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
            pct = (ratio - 1.0) * 100.0
            n_b = (row.get('baseline') or {}).get('n_launches', 0)
            n_c = (row.get('candidate') or {}).get('n_launches', 0)
            mde_pct = (row.get('mde') or 0.0) * 100.0
            meta = f'{pct:+.1f}%  n={n_b}/{n_c}  MDE {mde_pct:.1f}%  [{st}]'
            els.append(f'<text x="{width - 16}" y="{y + 4:.1f}" fill="{col}" font-size="11.5" text-anchor="end">{escape(meta)}</text>')

    # X ticks
    for tick_r in (0.90, 0.95, 0.97, 1.00, 1.03, 1.05, 1.10):
        if abs(math.log(tick_r)) <= max_log:
            xt = x_of(tick_r)
            els.append(f'<text x="{xt:.1f}" y="{height - 12}" fill="{MUTED}" font-size="11" text-anchor="middle">{(tick_r - 1) * 100:+.0f}%</text>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="Inter, Noto Sans, sans-serif">' + ''.join(els) + '</svg>'
    )


def render_context_scaling_svg(
    summary: list[dict[str, Any]],
    *,
    allocated_ctx: int | None = None,
    width: int = 920,
    height: int = 230,
) -> str:
    """Small multiples of metric vs populated context (log2 x-axis), with allocated ctx annotated."""
    by_metric: dict[str, list[dict[str, Any]]] = {}
    for r in summary:
        if r.get('length'):
            by_metric.setdefault(str(r['metric']), []).append(r)
    metrics = [m for m in ('ttft', 'prefill', 'decode') if m in by_metric] or list(by_metric)[:3]
    if not metrics:
        return ''
    pad = 16
    panel_w = (width - pad * (len(metrics) + 1)) / len(metrics)
    els: list[str] = [
        f'<rect width="100%" height="100%" fill="{PANEL}" rx="12" stroke="{EDGE}"/>',
        f'<text x="18" y="24" fill="{INK}" font-size="15" font-weight="700">Context Scaling (allocated ctx: {allocated_ctx or "unknown"})</text>',
    ]
    for pi, m in enumerate(metrics):
        rows = sorted(by_metric[m], key=lambda r: int(r['length']))
        px = pad + pi * (panel_w + pad)
        py = 38
        ph = height - 66
        els.append(f'<rect x="{px:.1f}" y="{py}" width="{panel_w:.1f}" height="{ph}" fill="{BG}" rx="8" stroke="{RULE}"/>')
        els.append(f'<text x="{px + 10:.1f}" y="{py + 18}" fill="{INK}" font-size="12.5" font-weight="600">{escape(m)}</text>')
        xs_raw = [math.log2(max(1, int(r['length']))) for r in rows]
        ys_raw = [
            v for r in rows
            for v in ((r.get('baseline') or {}).get('median'), (r.get('candidate') or {}).get('median'))
            if isinstance(v, (int, float)) and v > 0
        ]
        if not ys_raw:
            continue
        x_min, x_max = min(xs_raw), max(xs_raw)
        if x_min == x_max:
            x_min -= 1.0
            x_max += 1.0
        y_min, y_max = min(ys_raw) * 0.9, max(ys_raw) * 1.1
        if y_min == y_max:
            y_max += 1.0

        def map_pt(l_tok: int, val: float) -> tuple[float, float]:
            fx = (math.log2(max(1, l_tok)) - x_min) / (x_max - x_min)
            fy = (val - y_min) / (y_max - y_min)
            return px + 24 + fx * (panel_w - 40), py + ph - 24 - fy * (ph - 52)

        for arm, color in (('baseline', BLUE), ('candidate', AMBER)):
            pts = []
            for r in rows:
                v = (r.get(arm) or {}).get('median')
                if isinstance(v, (int, float)) and v > 0:
                    x, y = map_pt(int(r['length']), v)
                    pts.append((x, y))
                    els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}"/>')
            if len(pts) >= 2:
                d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
                els.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{d}"/>')
        # X axis labels
        for r in (rows[0], rows[-1]):
            x, _ = map_pt(int(r['length']), y_min)
            lbl = f'{int(r["length"]) // 1024}K' if int(r['length']) >= 1024 else str(r['length'])
            els.append(f'<text x="{x:.1f}" y="{py + ph - 7}" fill="{MUTED}" font-size="10" text-anchor="middle">{lbl}</text>')
    els.append(f'<text x="{width - 18}" y="24" fill="{MUTED}" font-size="11" text-anchor="end">Blue = baseline · Amber = candidate</text>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="Inter, Noto Sans, sans-serif">' + ''.join(els) + '</svg>'
    )


def render_strip_plot_svg(samples: list[dict[str, Any]], *, width: int = 920, height: int = 190) -> str:
    """Launch-coloured strip plot of raw samples in execution order."""
    if not samples:
        return ''
    # Pick first metric/length with samples
    first_key = (samples[0].get('metric'), samples[0].get('length'))
    pts = [s for s in samples if (s.get('metric'), s.get('length')) == first_key and isinstance(s.get('value'), (int, float))]
    if not pts:
        return ''
    vals = [float(p['value']) for p in pts]
    v_min, v_max = min(vals) * 0.98, max(vals) * 1.02
    if v_min == v_max:
        v_max += 1.0
    els = [
        f'<rect width="100%" height="100%" fill="{PANEL}" rx="12" stroke="{EDGE}"/>',
        f'<text x="18" y="26" fill="{INK}" font-size="15" font-weight="700">Variance Strip Plot — {escape(str(first_key[0]))}@{first_key[1]} (coloured by launch)</text>',
    ]
    for arm_idx, arm in enumerate(('baseline', 'candidate')):
        y_center = 72 + arm_idx * 68
        els.append(f'<text x="18" y="{y_center + 4}" fill="{INK}" font-size="13">{arm}</text>')
        arm_pts = [p for p in pts if p.get('arm') == arm]
        for idx, p in enumerate(arm_pts):
            fx = (float(p['value']) - v_min) / (v_max - v_min)
            x = 120 + fx * (width - 160)
            launch = int(p.get('launch', 1))
            jitter = ((idx % 5) - 2) * 4
            col = LAUNCH_COLORS[(launch - 1) % len(LAUNCH_COLORS)]
            els.append(f'<circle cx="{x:.1f}" cy="{y_center + jitter:.1f}" r="4.5" fill="{col}" opacity="0.9"/>')
    els.append(f'<text x="120" y="{height - 14}" fill="{MUTED}" font-size="11">{v_min:.2f}</text>')
    els.append(f'<text x="{width - 40}" y="{height - 14}" fill="{MUTED}" font-size="11" text-anchor="end">{v_max:.2f}</text>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="Inter, Noto Sans, sans-serif">' + ''.join(els) + '</svg>'
    )


def render_vram_stack_svg(preflight: dict[str, Any] | None, *, width: int = 920, height: int = 120) -> str:
    """Stacked VRAM headroom bar: model+KV, foreign/display, reserve line, and total VRAM."""
    if not preflight or not preflight.get('vram_total'):
        return ''
    tot = float(preflight['vram_total'])
    need = float(preflight.get('need_vram_estimate') or 0.0)
    foreign = sum(float(p.get('dedicated_mib', 0.0)) for p in (preflight.get('foreign_vram_by_process') or []))
    reserve = float(preflight.get('reserve_mib') or 0.0)
    bar_x, bar_w = 24, width - 48

    def w_of(mib: float) -> float:
        return max(0.0, min(bar_w, (mib / max(tot, 1.0)) * bar_w))

    w_need = w_of(need)
    w_for = w_of(foreign)
    x_res = bar_x + w_of(max(0.0, tot - reserve))
    els = [
        f'<rect width="100%" height="100%" fill="{PANEL}" rx="12" stroke="{EDGE}"/>',
        f'<text x="24" y="26" fill="{INK}" font-size="14" font-weight="700">VRAM Headroom (Total {tot / 1024:.1f} GiB · Reserve {reserve / 1024:.2f} GiB)</text>',
        f'<rect x="{bar_x}" y="44" width="{bar_w}" height="28" fill="{BG}" rx="6" stroke="{RULE}"/>',
        f'<rect x="{bar_x}" y="44" width="{w_need:.1f}" height="28" fill="{BLUE}" rx="4"/>',
        f'<rect x="{bar_x + w_need:.1f}" y="44" width="{w_for:.1f}" height="28" fill="{AMBER}"/>',
        f'<line x1="{x_res:.1f}" y1="38" x2="{x_res:.1f}" y2="78" stroke="{RED}" stroke-width="2" stroke-dasharray="4 3"/>',
        f'<text x="24" y="98" fill="{MUTED}" font-size="11.5">Blue: Model+KV ({need:.0f} MiB) · Amber: Foreign/Display ({foreign:.0f} MiB) · Red dashed: Total minus reserve</text>',
    ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="Inter, Noto Sans, sans-serif">' + ''.join(els) + '</svg>'
    )


def render_contention_timeline_svg(contention: dict[str, Any] | None, *, width: int = 920, height: int = 140) -> str:
    """Rendered ONLY when a contention flag or warning fired (Part 6.1 #6)."""
    if not contention:
        return ''
    if not contention.get('invalid') and not contention.get('warnings'):
        return ''
    per_arm = contention.get('per_arm') or []
    els = [
        f'<rect width="100%" height="100%" fill="{PANEL}" rx="12" stroke="{RED if contention.get("invalid") else AMBER}"/>',
        f'<text x="20" y="28" fill="{RED if contention.get("invalid") else AMBER}" font-size="15" font-weight="700">Contention Alert Timeline</text>',
    ]
    y = 52
    for idx, arm in enumerate(per_arm, 1):
        status = 'INVALID: ' + '; '.join(arm.get('invalid_reasons', [])) if arm.get('invalid') else 'ok'
        txt = (
            f'Arm {idx}: foreign_vram_max={arm.get("foreign_vram_max")} MiB · '
            f'3D_p95={arm.get("foreign_3d_util_p95")}% · shared_growth={arm.get("bench_shared_usage_growth")} MiB · '
            f'TDR={arm.get("tdr_events")} · {status}'
        )
        els.append(f'<text x="20" y="{y}" fill="{INK if arm.get("invalid") else MUTED}" font-size="12">{escape(txt)}</text>')
        y += 22
    for w in contention.get('warnings') or []:
        els.append(f'<text x="20" y="{y}" fill="{AMBER}" font-size="12">WARN: {escape(w)}</text>')
        y += 20
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{max(height, y + 16)}" '
        f'font-family="Inter, Noto Sans, sans-serif">' + ''.join(els) + '</svg>'
    )


def render_verdict_markdown(recipe: dict[str, Any]) -> str:
    """Render Part 6.2 one-page paste-ready Markdown verdict enforcing Part 6.5 honesty rules."""
    validate_honesty(recipe)
    headline, _ = _headline(recipe)
    source = recipe.get('source') or 'unknown'
    rel = recipe.get('release') or '?'
    cand_sha = recipe.get('revision') or '?'
    base_sha = recipe.get('baseline_revision') or '?'
    verdict = recipe.get('verdict')
    v_reasons = verdict.get('reasons', []) if isinstance(verdict, dict) else []
    mde_note = verdict.get('mde_note', '') if isinstance(verdict, dict) else ''
    cfg = recipe.get('config') or {}
    env = recipe.get('environment') or {}
    gpu = env.get('gpu') or {}
    cont = recipe.get('contention') or {}
    qual = recipe.get('quality') or {}
    design = recipe.get('design') or {}
    summary = recipe.get('summary') or []
    is_invalid = headline.startswith('INVALID')
    is_blocked = headline.startswith('BLOCKED')

    lines = [
        f'# {source} `{rel}` — **{headline}**',
        '',
        f'- Candidate: `{cand_sha}` vs Baseline: `{base_sha}`',
    ]
    if is_blocked:
        lines.append('')
        lines.append('> [!CAUTION]')
        lines.append('> **BLOCKED — Effective Server Configuration Mismatch between Arms**')
        for diff in cfg.get('diffs') or []:
            lines.append(f'> - `{diff["key"]}`: baseline=`{diff["baseline"]}` vs candidate=`{diff["candidate"]}`')
    elif is_invalid:
        lines.append('')
        lines.append('> [!WARNING]')
        lines.append('> **INVALID RUN — Contention / TDR / Demotion Detected (headline deltas suppressed)**')
        for arm in cont.get('per_arm') or []:
            for r in arm.get('invalid_reasons') or []:
                lines.append(f'> - {r}')
    else:
        if v_reasons:
            lines.append('- Summary: ' + '; '.join(v_reasons))
        if mde_note:
            lines.append(f'- Sensitivity: {mde_note}')

    if summary and not is_invalid and not is_blocked:
        lines.extend([
            '',
            '## Key Deltas',
            '',
            '| Metric | Context | Baseline (IQR) | Candidate (IQR) | Delta | 95% CI | n (launches/samples) | MDE | Status |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
        ])
        ordered = sorted(summary, key=lambda r: (0 if r.get('primary') else 1, str(r.get('metric')), r.get('length') or 0))
        for r in ordered:
            ctx_lbl = f'{r["length"]:,}' if r.get('length') else '—'
            b = r.get('baseline') or {}
            c = r.get('candidate') or {}
            b_cell = f'{b.get("median", "—")} ({b.get("iqr", "—")})'
            c_cell = f'{c.get("median", "—")} ({c.get("iqr", "—")})'
            ratio = r.get('ratio')
            delta_s = f'{(ratio - 1.0) * 100:+.1f}%' if isinstance(ratio, (int, float)) else '—'
            ci_l, ci_h = r.get('ci_low'), r.get('ci_high')
            ci_s = f'[{(ci_l - 1) * 100:+.1f}%, {(ci_h - 1) * 100:+.1f}%]' if (ci_l and ci_h) else '— (uncalibrated)'
            n_s = f'{b.get("n_launches", 0)}/{c.get("n_launches", 0)} ({b.get("n_samples", 0)}/{c.get("n_samples", 0)})'
            mde_s = f'{r["mde"] * 100:.1f}%' if r.get('mde') else '—'
            tag = f'**{r["status"]}**' if r.get('primary') else r['status']
            lines.append(f'| {r["metric"]} | {ctx_lbl} | {b_cell} | {c_cell} | {delta_s} | {ci_s} | {n_s} | {mde_s} | {tag} |')

    # Quality block
    if qual:
        lines.extend(['', '## Quality'])
        if 'kld_mean' in qual and qual['kld_mean'] is not None:
            lines.append(
                f'- KLD mean: `{qual["kld_mean"]:.5f}` (p99 `{qual.get("kld_p99")}`), '
                f'top-1 agreement: `{(qual.get("top1_agreement") or 0) * 100:.2f}%`, '
                f'PPL ratio: `{qual.get("ppl_ratio")}`'
            )
        elif qual.get('status'):
            lines.append(f'- Quality status: `{qual["status"]}` ({qual.get("reason", "")})')

    # Environment & contention
    lines.extend([
        '',
        '## Environment & Contention',
        f'- Platform: `{env.get("platform_kind", "unknown")}` · OS: `{env.get("os", "?")} {env.get("os_build", "")}` · Kernel: `{env.get("kernel", "?")}`',
        f'- GPU: `{gpu.get("name", "?")}` · Driver: `{gpu.get("driver_version", "?")}` · Display GPU: `{gpu.get("is_display")}` · TDR delay: `{env.get("tdr_delay_s")}`',
        f'- Allocated ctx: `{recipe.get("context_size")}` · Effective config match: `{cfg.get("effective_match")}` · Lease: `{(recipe.get("lease") or {}).get("kind", "local")}`',
    ])
    for error in recipe.get('report_errors', []):
        lines.append(f'- Report error: {error}')
    for w in cont.get('warnings') or []:
        lines.append(f'- Contention warning: {w}')

    # Reproducibility block
    lines.extend([
        '',
        '## Reproducibility',
        f'- Design: blocks=`{design.get("blocks")}`, order=`{design.get("order")}`, seed=`{design.get("randomization_seed")}`',
        f'- Rerun: `autobench rerun recipe.json`',
        '',
        '![Verdict Forest Plot](verdict.svg)',
    ])
    return '\n'.join(lines) + '\n'


def render_single_file_html(recipe: dict[str, Any], *, samples: list[dict[str, Any]] | None = None) -> str:
    """Render standalone single-file HTML report (inline SVG, zero JS, zero CDN)."""
    validate_honesty(recipe)
    headline, color = _headline(recipe)
    summary = recipe.get('summary') or []
    forest = render_forest_svg(summary)
    scaling = render_context_scaling_svg(summary, allocated_ctx=recipe.get('context_size'))
    strip = render_strip_plot_svg(samples or [])
    vram = render_vram_stack_svg(recipe.get('preflight'))
    timeline = render_contention_timeline_svg(recipe.get('contention'))
    md_text = render_verdict_markdown(recipe)

    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{escape(str(recipe.get("source", "autobench")))} {escape(str(recipe.get("release", "")))} — {escape(headline)}</title>
<style>
  body {{ background: {BG}; color: {INK}; font-family: Inter, system-ui, sans-serif; margin: 24px auto; max-width: 980px; line-height: 1.5; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: 700; background: {PANEL}; border: 1px solid {color}; color: {color}; }}
  .panel {{ margin: 16px 0; }}
  pre {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 10px; padding: 14px; overflow-x: auto; font-size: 12.5px; color: {MUTED}; }}
  svg {{ max-width: 100%; height: auto; display: block; margin: 12px 0; }}
</style>
</head>
<body>
  <h1>{escape(str(recipe.get("source", "autobench")))} <code>{escape(str(recipe.get("release", "")))}</code></h1>
  <div class="badge">{escape(headline)}</div>
  <div class="panel">{forest}</div>
  {f'<div class="panel">{scaling}</div>' if scaling else ''}
  {f'<div class="panel">{strip}</div>' if strip else ''}
  {f'<div class="panel">{vram}</div>' if vram else ''}
  {f'<div class="panel">{timeline}</div>' if timeline else ''}
  <details><summary>Markdown Verdict &amp; Reproducibility</summary><pre>{escape(md_text)}</pre></details>
</body>
</html>
'''


def write_verdict_bundle(
    run_dir: str | Path,
    recipe: dict[str, Any],
    *,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Write recipe.json, verdict.svg, report.html, and VERDICT.md from canonical recipe JSON."""
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    validate_honesty(recipe)
    files: dict[str, Path] = {}
    p_json = out / 'recipe.json'
    p_json.write_text(json.dumps(recipe, indent=2) + '\n')
    files['recipe'] = p_json

    p_svg = out / 'verdict.svg'
    p_svg.write_text(render_forest_svg(recipe.get('summary') or []))
    files['svg'] = p_svg

    p_html = out / 'report.html'
    p_html.write_text(render_single_file_html(recipe, samples=samples))
    files['html'] = p_html

    p_md = out / 'VERDICT.md'
    p_md.write_text(render_verdict_markdown(recipe))
    files['markdown'] = p_md
    return files
