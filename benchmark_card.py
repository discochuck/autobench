"""Render a portable benchmark-metrics.json receipt as a shareable PNG, offline."""
import argparse
from datetime import datetime, timezone
from html import escape
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile
import textwrap
from subprocess import run as execute


def table(title, caption, columns, rows, digits=2):
    return dict(title=title, caption=caption, columns=columns, rows=rows, digits=digits)


def row(label, values, *, note='', counts=None):
    record = dict(label=label, values=values)
    if note:
        record['note'] = note
    if counts is not None:
        record['counts'] = counts
    return record


def sample_table(title, caption, columns, workloads, samples):
    """Summarize each observed cell independently, retaining its sample count."""
    rows = []
    for workload, note in workloads.items():
        cells = [[x for x in samples(workload, col) if x is not None and math.isfinite(x) and x > 0]
                 for col in columns]
        rows.append(row(workload, [median(cell) if cell else None for cell in cells],
                        note=note, counts=[len(cell) for cell in cells]))
    return table(title, caption, columns, rows)


def gguf_tables(ledger):
    """Use verified input lengths from each probe; bracket controls stay separate."""
    measured = [r for r in ledger if r.get('ok') and 'short_samples' in r and 'prefills' in r]
    if not measured:
        return []
    groups = {}
    columns = []
    for arm in measured:
        col = arm['label']
        if col not in columns:
            columns.append(col)
        probe_sets = [('decode', arm['samples']), ('ttft', arm['short_samples'])]
        probe_sets.extend(('prefill', p.get('samples', [])) for p in arm['prefills'].values())
        for kind, probes in probe_sets:
            for probe in probes:
                timing = probe['timings']
                n = timing.get('prompt_n')
                if not n or timing.get('cache_n') != 0:
                    continue
                values = {'Time to first token':probe.get('ttft_s')}
                if timing.get('predicted_n', 0) > 1:
                    values['Decode'] = timing.get('predicted_per_second')
                if kind == 'prefill':
                    values['Prefill'] = timing.get('prompt_per_second')
                for key, value in values.items():
                    if value is not None and value > 0:
                        groups.setdefault((key, n, col), []).append(value)
    sections = []
    for name, caption in [('Decode','tok/s  ·  engine timing'), ('Prefill','tok/s  ·  cold engine timing'),
                          ('Time to first token','seconds  ·  first streamed output')]:
        lengths = sorted({n for key,n,col in groups if key == name})
        if lengths:
            by_label = {f'{n:,} tokens':n for n in lengths}
            section = sample_table(name, caption, columns, dict.fromkeys(by_label, ''),
                lambda label, col: groups.get((name, by_label[label], col), []))
            section['axis'] = 'INPUT LENGTH'
            sections.append(section)
    return sections


def comparison_tables(samples, profile):
    tables = []
    for metric in sorted({s['metric'] for s in samples}):
        cells = {}
        points = [s for s in samples if s['metric'] == metric]
        lengths = {s.get('length') for s in points}
        if None not in lengths and not any(s.get('target_length', s.get('length')) != s.get('length') for s in points):
            lengths.update(profile.get('prefill_lengths', []))
        for s in points:
            by_launch = cells.setdefault((s.get('length'), s['arm']), {})
            by_launch.setdefault(s['launch'], []).append(s['value'])
        rows = []
        for length in sorted(lengths, key=lambda n: n or 0):
            groups = [cells.get((length, arm), {}) for arm in ('baseline', 'candidate')]
            vals = [median(median(v) for v in g.values()) if g else None for g in groups]
            record = row(f'{length:,} tokens' if length else 'Panel', vals,
                         counts=[sum(map(len, g.values())) for g in groups])
            record['launch_counts'] = list(map(len, groups))
            rows.append(record)
        sources = ', '.join(sorted({s.get('source', 'unspecified') for s in points}))
        section = table(metric.replace('_', ' ').capitalize(),
                        f"{points[0].get('unit', '')} · {sources} · median of launch medians · n = observations",
                        ['Baseline', 'Candidate'], rows, 5 if metric in ('ttft', 'itl_p95') else 2)
        section['axis'] = 'MEASURED INPUT'
        tables.append(section)
    return tables


def worker_metrics(directory, summary):
    job = summary['job']
    profile, release = job['profile'], job['release']
    result = summary.get('result') or summary.get('partial_performance') or {}
    metrics = result.get('metrics', {})
    roles = [role for role in ('baseline', 'matched', 'tuned')
             if any(values.get(role) is not None for values in metrics.values())]
    ledger_file = directory / 'ledger.jsonl'
    sections = []
    if ledger_file.is_file():
        with ledger_file.open() as ledger:
            sections = gguf_tables(json.loads(line) for line in ledger if line.strip())
    from_samples = {section['title'] for section in sections}
    names = {'baseline': 'Baseline', 'matched': 'Candidate', 'tuned': 'Tuned'}
    groups = {}
    for label, values in metrics.items():
        group = next((title for token, title in [('decode', 'Decode'), ('prefill', 'Prefill'),
                      ('ttft', 'Time to first token')] if token in label.lower()), 'Other measurements')
        if group not in from_samples:
            groups.setdefault(group, []).append(row(label, [values.get(role) for role in roles]))
    for name in ('Decode', 'Prefill', 'Time to first token', 'Other measurements'):
        if name in groups:
            sections.append(table(name, 'Adapter-reported values', [names[r] for r in roles], groups[name], 3))
    sources = [f for f in ('job.json', 'result.json', 'summary.json', 'environment.json',
                           'models.json', 'ledger.jsonl', 'performance.json') if (directory / f).is_file()]
    host = summary.get('host', {}).get('node') or 'Host unrecorded'
    date = datetime.fromtimestamp((directory / 'summary.json').stat().st_mtime, timezone.utc).date()
    details = [['Run', result.get('reason') or summary.get('error') or summary['status']],
               ['Revisions', f"Baseline {profile['baseline']['revision']}\nCandidate {release['revision']}"]]
    if from_samples and not result.get('samples'):
        details.append(['Method', 'Input length comes from server usage. Cells show the median of the displayed number of cold samples. Control columns retain execution order.'])
    env_file = directory / 'environment.json'
    if env_file.is_file():
        env = json.loads(env_file.read_text())
        for role, config in env.get('configurations', {}).items():
            if isinstance(config, dict) and config.get('args'):
                details.append([role.capitalize() + ' settings', ' '.join(map(str, config['args']))])
    if (directory / 'models.json').is_file():
        models = json.loads((directory / 'models.json').read_text())
        if isinstance(models, dict):
            details.append(['Model files', '\n'.join(f'{k}  {Path(v).name}' for k, v in models.items() if isinstance(v, str))])
    if result.get('samples') and 'arm' in result['samples'][0]:
        sections = comparison_tables(result['samples'], profile)
        if 'Word error rate (%)' in metrics:
            wer = metrics['Word error rate (%)']
            sections.append(table('Word error rate', 'Percent · lower is better', ['Baseline', 'Candidate'],
                                  [row('Transcription', [wer['baseline'], wer['matched']])]))
        gpu = (summary.get('environment') or {}).get('gpu') or {}
        details.append(['Environment', f"{gpu.get('name', '?')} · driver {gpu.get('driver_version', '?')} · allocated context {profile.get('context_size', '?')}"])
        for warning in (result.get('contention') or {}).get('warnings', []):
            details.append(['Warning', warning])
    return dict(schema_version=1, title=job['source'].split('/')[-1],
                kicker=f"{host}  /  {date} UTC", description=f"{release['label']}  ·  {profile.get('workload', 'Benchmark attempt')}  ·  {summary['status']}",
                sections=sections, details=details, sources=sources)


BG, PANEL, EDGE = '#0b101a', '#121b2a', '#283347'
INK, MUTED, RULE = '#f5f7fc', '#abb9d0', '#2a3547'
SERIES = ('#a7bcff', '#f3c891', '#98d9c1', '#d3b6f4', '#94d6f1')


def wrap(value, width, size):
    # Leave room for proportional glyphs. Long pins and file names may break.
    limit = max(5, int(width / (size * .61)))
    return [line for part in str(value).splitlines() for line in
            (textwrap.wrap(part, limit, break_on_hyphens=False) or [''])] or ['']


def render_svg(card):
    if card.get('schema_version') != 1:
        raise ValueError('Unsupported benchmark metrics version')
    width, margin = 1320, 44
    content = width - 2 * margin
    elements = []
    def rect(x, y, w, h, color, radius=0, stroke='none'):
        elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}" stroke="{stroke}"/>')
    def label(x, y, value, size=18, color=INK, weight=400, anchor='start'):
        value = escape(str(value))
        elements.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>')
    def block(x, y, value, size, area, color, weight=400):
        for line in wrap(value, area, size):
            label(x, y + size, line, size, color, weight)
            y += int(size * 1.45)
        return y

    y = block(margin, 32, card['kicker'].upper(), 15, content, SERIES[0], 700) + 6
    y = block(margin, y, card['title'], 38, content, INK, 700)
    y = block(margin, y, card['description'], 19, content, MUTED) + 19

    # Visual summary: 4-tile KPI strip + 02 Diverging Butterfly (left) + 07 Delta Heatmap (right)
    def _delta_pct(vals, lower_is_better=False):
        if len(vals) < 2:
            return None
        b_vals = [vals[0]] + ([vals[2]] if len(vals) >= 3 and isinstance(vals[2], (int, float)) else [])
        b_vals = [v for v in b_vals if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0]
        c = vals[1]
        if not b_vals or not isinstance(c, (int, float)) or isinstance(c, bool) or not math.isfinite(c) or c <= 0:
            return None
        base = sum(b_vals) / len(b_vals)
        pct = ((base - c) / base * 100.0) if lower_is_better else ((c - base) / base * 100.0)
        return pct

    def _cand_val(vals):
        return vals[1] if len(vals) >= 2 and isinstance(vals[1], (int, float)) and not isinstance(vals[1], bool) and math.isfinite(vals[1]) else None

    sec_map = {s.get('title', '').lower(): s for s in card.get('sections', [])}
    pp_sec = sec_map.get('prefill')
    tg_sec = sec_map.get('decode')
    ttft_sec = sec_map.get('time to first token')
    other_sec = sec_map.get('other measurements')
    compact_rendered = False
    if pp_sec and tg_sec:
        def _pair(vals):
            if len(vals) < 2:
                return None
            b_vals = [vals[0]] + ([vals[2]] if len(vals) >= 3 and isinstance(vals[2], (int, float)) else [])
            b_vals = [v for v in b_vals if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0]
            c = vals[1]
            if not b_vals or not isinstance(c, (int, float)) or isinstance(c, bool) or not math.isfinite(c) or c <= 0:
                return None
            base = sum(b_vals) / len(b_vals)
            return base, c, (c - base) / base * 100.0

        pp_pairs = {r['label']: _pair(r['values']) for r in pp_sec.get('rows', [])}
        tg_pairs = {r['label']: _pair(r['values']) for r in tg_sec.get('rows', [])}
        buckets = []
        seen = set()
        for r in pp_sec.get('rows', []):
            lbl = r['label']
            short = lbl
            digits = ''.join(ch for ch in lbl if ch.isdigit())
            if digits and int(digits) >= 1000:
                short = f'{round(int(digits) / 1024)}K'
            if short in seen:
                continue
            pp_p = pp_pairs.get(lbl)
            tg_p = tg_pairs.get(lbl)
            if pp_p and tg_p:
                seen.add(short)
                buckets.append((short, pp_p, tg_p))
        buckets = buckets[:6]
        if buckets:
            compact_rendered = True
            # Prominent A (Base) -> B (Candidate) comparison banner
            cols_hdr = pp_sec.get('columns', [])
            base_lbl = str(cols_hdr[0]).replace(' (before)', '').replace(' before', '') if len(cols_hdr) >= 1 else 'Baseline'
            cand_lbl = str(cols_hdr[1]) if len(cols_hdr) >= 2 else 'Candidate'
            rect(margin, y, content, 42, PANEL, 10, EDGE)
            label(margin + 18, y + 27, f'BASE (A):  {base_lbl}', 15, MUTED, 700)
            label(margin + content / 2, y + 27, '→', 18, SERIES[0], 700, 'middle')
            label(margin + content - 18, y + 27, f'CANDIDATE (B):  {cand_lbl}', 15, INK, 700, 'end')
            y += 56

            # 4-tile KPI strip
            short_dec_row = tg_sec['rows'][0] if tg_sec.get('rows') else None
            short_dec = _cand_val(short_dec_row['values']) if short_dec_row else None
            short_dec_d = _delta_pct(short_dec_row['values']) if short_dec_row else None
            pp_cands = [(_cand_val(r['values']), _delta_pct(r['values'])) for r in pp_sec.get('rows', []) if _cand_val(r['values']) is not None]
            best_pp, best_pp_d = max(pp_cands, key=lambda t: t[0]) if pp_cands else (None, None)
            startup_v, vram_v = None, None
            for r in (other_sec or {}).get('rows', []):
                rl = r['label'].lower()
                if 'startup' in rl:
                    startup_v = _cand_val(r['values'])
                elif 'gpu peak' in rl or 'vram' in rl:
                    vram_v = _cand_val(r['values'])
            kpis = [
                ('SHORT DECODE', f'{short_dec:.1f} tok/s' if short_dec else '—', f'{short_dec_d:+.1f}% vs A' if short_dec_d is not None else '', '#10b981' if (short_dec_d or 0) >= 0 else '#f43f5e'),
                ('PEAK PREFILL', f'{best_pp:,.0f} tok/s' if best_pp else '—', f'{best_pp_d:+.1f}% vs A' if best_pp_d is not None else '', '#10b981' if (best_pp_d or 0) >= 0 else '#f43f5e'),
                ('STARTUP', f'{startup_v:.2f} s' if startup_v is not None else '—', 'cold boot to ready', SERIES[0]),
                ('PEAK VRAM', f'{vram_v / 1024:.2f} GiB' if vram_v is not None else '—', f'{vram_v:,.0f} MiB' if vram_v is not None else '', SERIES[0]),
            ]
            kpi_w = (content - 3 * 14) / 4
            for i, (ktitle, kval, ksub, kcol) in enumerate(kpis):
                kx = margin + i * (kpi_w + 14)
                rect(kx, y, kpi_w, 86, PANEL, 12, EDGE)
                label(kx + 18, y + 26, ktitle, 12, MUTED, 700)
                label(kx + 18, y + 54, kval, 24, INK, 700)
                if ksub:
                    label(kx + 18, y + 74, ksub, 12, kcol, 600)
            y += 102

            # A2 Bullet Charts: Prefill (left) + Decode (right)
            half = (content - 16) / 2
            panel_h = 84 + len(buckets) * 38
            lx, rx = margin, margin + half + 16
            rect(lx, y, half, panel_h, PANEL, 13, EDGE)
            rect(rx, y, half, panel_h, PANEL, 13, EDGE)
            label(lx + 22, y + 32, 'PREFILL THROUGHPUT (A vs B)', 16, INK, 700)
            label(lx + 22, y + 50, 'White tick = Base (A)  ·  Bar = Candidate (B) tok/s', 12, MUTED)
            label(rx + 22, y + 32, 'DECODE THROUGHPUT (A vs B)', 16, INK, 700)
            label(rx + 22, y + 50, 'White tick = Base (A)  ·  Bar = Candidate (B) tok/s', 12, MUTED)

            pp_max = max(max(b[1][0], b[1][1]) for b in buckets) * 1.12
            tg_max = max(max(b[2][0], b[2][1]) for b in buckets) * 1.12
            track_w = half - 220

            def _bullet(px, ry, short, base_v, cand_v, delta_p, vmax, fmt):
                label(px + 62, ry + 5, short, 13, INK, 700, 'end')
                tx = px + 74
                rect(tx, ry - 9, track_w, 18, '#1e293b', 4)
                bw = max(4.0, (cand_v / vmax) * track_w)
                col = '#10b981' if delta_p >= 2.0 else ('#f43f5e' if delta_p <= -2.0 else '#64748b')
                rect(tx, ry - 6, bw, 12, col, 3)
                ax = tx + (base_v / vmax) * track_w
                elements.append(f'<line x1="{ax:.1f}" y1="{ry - 12}" x2="{ax:.1f}" y2="{ry + 12}" stroke="#f8fafc" stroke-width="2.5"/>')
                val_txt = f'{format(cand_v, fmt)} ({delta_p:+.1f}%)'
                label(tx + track_w + 10, ry + 5, val_txt, 12, col if abs(delta_p) >= 2.0 else INK, 700, 'start')

            for i, (short, pp_p, tg_p) in enumerate(buckets):
                ry = y + 80 + i * 38
                _bullet(lx, ry, short, pp_p[0], pp_p[1], pp_p[2], pp_max, ',.0f')
                _bullet(rx, ry, short, tg_p[0], tg_p[1], tg_p[2], tg_max, '.1f')

            y += panel_h + 15

    for section in ([] if compact_rendered else card['sections']):
        columns = section['columns']
        limit = max(1, min(6, int(section.get('columns_per_panel', 5))))
        for start in range(0, len(columns), limit):
            headers = columns[start:start + limit]
            first_w = 250 if len(headers)==6 else 355
            cell_w = (content - 52 - first_w) / len(headers)
            x = margin + 26
            # Lay out the contents first so long labels set the panel height.
            panel_at = len(elements)
            top = y
            label(x, y + 39, section['title'], 24, INK, 700)
            y = block(x, y + 48, section['caption'], 15, content - 52, MUTED) + 9
            labels = [wrap(h, cell_w - 12, 16) for h in headers]
            header_h = max(len(lines) for lines in labels) * 21
            label(x, y + header_h, section.get('axis', 'WORKLOAD'), 14, MUTED, 700)
            for i, lines in enumerate(labels):
                for j, line in enumerate(lines):
                    label(x + first_w + (i+1) * cell_w, y + header_h - 21*(len(lines)-1-j),
                          line, 16, SERIES[(start+i) % len(SERIES)], 700, 'end')
            y += header_h + 11
            for entry in section['rows']:
                if len(entry['values']) != len(columns):
                    raise ValueError(f"Value count differs from columns in {section['title']}")
                rect(x, y, content - 52, 1, RULE)
                bottom = block(x, y + 8, entry['label'], 18, first_w - 15, INK, 600)
                if entry.get('note'):
                    bottom = block(x, bottom - 1, entry['note'], 14, first_w - 15, MUTED)
                for i, val in enumerate(entry['values'][start:start + len(headers)]):
                    pos = x + first_w + (i+1)*cell_w
                    numeric = isinstance(val, (float, int)) and not isinstance(val, bool)
                    formatted = format(val, f",.{section.get('digits', 2)}f") if numeric and math.isfinite(val) else ('—' if val is None else str(val))
                    best = start+i in entry.get('highlight', [])
                    lines = wrap(formatted, cell_w - 10, 19)
                    for j, line in enumerate(lines):
                        label(pos, y + 27 + j*25, line, 19, INK if best else SERIES[(start+i) % len(SERIES)], 700 if best else 500, 'end')
                    bottom = max(bottom, y + 32 + (len(lines)-1)*25)
                    if entry.get('counts') and val is not None:
                        count = entry['counts'][start+i]
                        label(pos, y + 46, f'n = {count}', 13, MUTED, anchor='end')
                        bottom = max(bottom, y + 49)
                y = bottom + 8
            y += 9
            rect(margin, top, content, y-top, PANEL, 13, EDGE)
            elements.insert(panel_at, elements.pop())
            y += 15

    half = (content - 16) / 2
    for start in range(0, len(card['details']), 2):
        cards = card['details'][start:start+2]
        behind_text = len(elements)
        bottom = y
        for i, (title, body) in enumerate(cards):
            w = content if len(cards) == 1 else half
            x = margin + i*(half + 16)
            label(x+22, y+34, title, 20, INK, 700)
            end = block(x+22, y+47, body, 16, w-44, MUTED) + 18
            bottom = max(bottom, end)
        for i in range(len(cards)):
            rect(margin+i*(half+16), y, content if len(cards)==1 else half, bottom-y, PANEL, 13, EDGE)
            elements.insert(behind_text, elements.pop())
        y = bottom + 15
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{y+14}" '
            f'font-family="Inter, Noto Sans, sans-serif"><rect width="100%" height="100%" fill="{BG}"/>'
            + ''.join(elements) + '</svg>')


def save_card(directory, card):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    svg = render_svg(card)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        temp = Path(tmp)
        metrics = temp / 'benchmark-metrics.json'
        metrics.write_text(json.dumps(card, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        svg_path = temp / 'benchmark.svg'
        svg_path.write_text(svg)
        os.replace(metrics, directory / metrics.name)
        os.replace(svg_path, directory / svg_path.name)
        png = temp / 'benchmark.png'
        try:
            execute(['rsvg-convert', '--format=png', '--output', str(png)], input=svg.encode(),
                    timeout=60, check=True)
            os.replace(png, directory / png.name)
        except FileNotFoundError as exc:
            raise RuntimeError('PNG requires rsvg-convert on PATH. SVG and numeric receipt saved.') from exc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path, help='benchmark-metrics.json or worker summary.json')
    parser.add_argument('--output', type=Path, help='Defaults to the receipt directory')
    args = parser.parse_args()
    data = json.loads(args.receipt.read_text())
    if args.receipt.name == 'summary.json':
        data = worker_metrics(args.receipt.parent, data)
    output = args.output or args.receipt.parent
    if output.resolve() != args.receipt.parent.resolve():
        data['sources'] = [os.path.relpath(args.receipt.parent / p, output) for p in data.get('sources', [])]
    save_card(output, data)
