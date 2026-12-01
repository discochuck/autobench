"""Render benchmark cards and the report from the saved native measurements."""
from html import escape
import json
from pathlib import Path
import re
import sys

here = Path(__file__).resolve().parent
repo = here.parent
root = Path.home() / 'models/amd-llm'
sys.path[:0] = [str(repo), str(root / 'maya-ik2-v1.1.83/tools'),
                str(repo / 'inkling-strata-0219/pinned')]
from benchmark_card import row, save_card, table
from strata_tokenizer import Tokenizer
from inkling_dialect import InklingDialect
from run import baseline, levers, read_lines, read_optional, save

labels = {'decode': 'Decode (output tok/s)', 'prefill': 'Cold prefill (input tok/s)', 'ttft': 'Client TTFT (s)'}
display_names = {'chunk5120': '5,120-token chunk', 'reserve960': '960 MiB reserve',
                 'prefetch8': 'Expert prefetch (8)'}
full_lengths = (3616, 7712, 15904, 32288, 65056, 130592)
screen_lengths = (3616, 15904)

def value(record, length, metric):
    return record.get('timings', {}).get(str(length), {}).get(metric)

def number(val):
    return '—' if val is None else f'{val:,.2f}'

def quality(name):
    wanted = {'arithmetic': {'answer': '42'}, 'held-reason': {'answer': '336'},
              'held-tool': {'answer': {'name': 'lookup_station', 'args': {'station': 'Cedar'}}},
              'held-tool-result': {'answer': 'ZY79H'}} | read_optional(here / 'retrieval-expected.json')
    tokenizer = Tokenizer.from_dir(root / 't3-integration/pi-maya/tokenizer')
    checks = {}
    for sample in read_lines(here / 'arms' / name / 'samples.jsonl'):
        case = sample['case']
        if case not in wanted:
            continue
        raw = tokenizer.decode(sample['ids'])
        answer = ''.join(piece for kind, piece in InklingDialect().feed_channels(raw, final=True)
                         if kind == 'content').strip()
        if case == 'held-tool':
            match = re.search(r'<\|content_invoke_tool_json\|>(\{.*?\})(?:<\||$)', raw, re.S)
            try:
                answer = json.loads(match[1]) if match else None
            except ValueError:
                answer = raw
        expected = wanted[case]
        ok = (answer == expected['answer'] and sample['input'] == expected.get('input', sample['input'])
              and sample['finish'] == 'stop' and sample['cache'] == 0)
        checks[case] = {'passed': ok, 'answer': answer, 'expected': expected['answer'], 'input': sample['input'],
                        'prefill': sample['prefill'], 'ttft': sample['ttft'], 'output': sample['output'],
                        'finish': sample['finish']}
    return checks

def card(name, title, columns, records, lengths, decision):
    sections = []
    for key, label in labels.items():
        sections.append(table(label, 'Median of uncached samples with a 131,072-token allocation.', columns, [
            row(f'{length:,} input tokens', [value(record, length, key) for record in records],
                counts=[value(record, length, 'n') or 0 for record in records]) for length in lengths
        ]))
    sections.append(table('Whole-board GPU memory and startup', 'HIP stop threshold of 16,384 MiB.', columns, [
        row('Peak board memory (MiB)', [record.get('peak_mib') for record in records]),
        row('Time to engine readiness (s)', [record.get('startup_s') for record in records]),
    ]))
    save_card(here / 'cards' / name, {
        'schema_version': 1,
        'allocated_context_tokens': 131072,
        'memory_guard_mib': 16384,
        'drafting': 'off',
        'engine': 'Maya v1.1.87',
        'model': 'Inkling 2 Mini Abliterated Aggressive UD-Q4_K_XL',
        'kicker': 'RX 9070 XT · Maya v1.1.87 · 128K allocated',
        'title': title,
        'description': 'Inkling 2 Mini Abliterated Aggressive UD-Q4_K_XL with FP8 KV, one slot, and drafting off.',
        'sections': sections,
        'details': [['Outcome', decision]],
        'sources': ['../../ledger.jsonl', '../../PLAN.md'],
    })
    return f'[Card](cards/{name}/benchmark.png) · [Numeric receipt](cards/{name}/benchmark-metrics.json)'

def verdict(decision):
    if not decision:
        return 'Comparison incomplete.'
    def describe(result):
        if 'reason' in result:
            return result['reason']
        changes = result['change_vs_faster_control_pct']
        best = max((v, k) for k, v in changes.items() if not k.endswith('/ttft'))
        worst = min((v, k) for k, v in changes.items())
        return (f'best throughput {best[0]:+.1f}% ({best[1]}), worst measured change {worst[0]:+.1f}% '
                f'({worst[1]}), greedy tokens {"matched" if result["exact"] else "differed"}, '
                f'GPU headroom {result["headroom_mib"]:,.0f} MiB')
    status = 'Passed screen' if decision['accepted'] else 'Rejected'
    line = f'{status}. First bracket had {describe(decision["first"])}.'
    if decision['repeat']:
        line += f' Repeat had {describe(decision["repeat"])}.'
    return line

def qualifies(control, candidate, checks):
    if not control.get('valid') or not candidate.get('valid') or candidate['peak_mib'] > 16128:
        return False
    if len(checks) != 6 or not all(check['passed'] for check in checks.values()):
        return False
    a = read_lines(here / 'arms/capacity-control/samples.jsonl')
    b = read_lines(here / 'arms/capacity-candidate/samples.jsonl')
    if len(a) != len(b) or any(x['ids'] != y['ids'] for x, y in zip(a, b)):
        return False
    for length in full_lengths:
        for key in labels:
            first, second = value(control, length, key), value(candidate, length, key)
            if not first or not second or (first / second if key == 'ttft' else second / first) < .97:
                return False
    return True

def chart(entries):
    if not entries:
        return
    rows = []
    scale = max(6, *(abs(gain) for _, gain in entries))
    for label, gain in entries:
        width = abs(gain) / scale * 49
        left = 50 if gain >= 0 else 50 - width
        direction = 'positive' if gain >= 0 else 'negative'
        rows.append(f'<div class="row"><span>{escape(label)}</span><div class="track" aria-hidden="true">'
                    f'<i class="{direction}" style="left:{left:.3f}%;width:{width:.3f}%"></i></div>'
                    f'<strong>{gain:+.1f}%</strong></div>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Inkling tuning comparison</title><style>
body{font:14px var(--font-sans);color:var(--foreground);margin:0}
h3{font-size:16px;margin:5px 0} p{color:var(--muted);margin:0 0 12px}
.row{display:grid;grid-template-columns:minmax(145px,5fr) minmax(66px,6fr) 51px;align-items:center;gap:9px;min-height:32px}
.track{position:relative;height:16px;background:var(--secondary);border-radius:4px}
.track:before{content:"";position:absolute;left:50%;height:100%;border-left:1px solid var(--border)}
i{position:absolute;height:100%;border-radius:3px;min-width:1px}
.positive{background:var(--chart-1)}.negative{background:var(--chart-4)}
strong{text-align:right;font-variant-numeric:tabular-nums}
</style><main><h3>Inkling 128K tuning screen</h3>
<p>Throughput change versus the faster adjacent control for each metric</p>
"""
    (here / 'comparison.html').write_text(html + '\n'.join(rows) + '</main></html>\n')

def gateway_card(gateway):
    column = ['Maya v1.1.87 · deployed / drafting off']
    rows = gateway['retrieval']
    sections = [
        table('Exact retrieval prefill', 'Cold gateway requests with 131,072 tokens allocated.', column,
              [row(f'{item["input"]:,} input tokens', [item['prefill'] if item['passed'] else None], counts=[1])
               for item in rows]),
        table('Exact retrieval client TTFT', 'Seconds. The first request includes gateway startup.', column,
              [row(f'{item["input"]:,} input tokens', [item['ttft'] if item['passed'] else None], counts=[1])
               for item in rows]),
    ]
    if gateway.get('gpu'):
        sections.append(table('GPU peak', 'MiB sampled by the gateway guard.', column,
                              [row('Whole-board memory', [gateway['gpu']['peak_board_mib']])]))
    save_card(here / 'cards/gateway', {
        'schema_version': 1,
        'kicker': 'RX 9070 XT · Maya v1.1.87 · 128K allocated',
        'title': 'Inkling gateway retrieval',
        'description': 'Inkling 2 Mini Abliterated Aggressive UD-Q4_K_XL, FP8 KV, one slot.',
        'allocated_context_tokens': 131072,
        'sections': sections,
        'details': [['Result', gateway['status']]],
        'sources': ['../../gateway-qualification/summary.json'],
    })
    return '[Gateway card](cards/gateway/benchmark.png) · [Numeric receipt](cards/gateway/benchmark-metrics.json)'

def main():
    records = {r['name']: r for r in read_lines(here / 'ledger.jsonl')}
    decisions = {d['name']: d for d in (read_optional(here / 'decisions.json') or [])}
    selected = read_optional(here / 'screen-selection.json')
    status = read_optional(here / '.labflow/status.json')
    initial = records.get('control-start', {})
    capacity = {name: records[name] for name in ('capacity-control', 'capacity-candidate') if name in records}
    interrupted = 'capacity-control' not in capacity and (here / 'arms/capacity-control/samples.jsonl').is_file()
    if interrupted:
        folder = here / 'arms/capacity-control'
        rows = [row for row in read_lines(folder / 'samples.jsonl')
                if row['case'].isdecimal() and row['cache'] == 0]
        memory = read_lines(folder / 'memory.jsonl')
        capacity['capacity-control'] = {
            'valid': False,
            'record_type': 'completed samples from interrupted native arm',
            'peak_mib': max((sample[1] for sample in memory), default=None),
            'startup_s': read_optional(folder / 'startup.json').get('ready_s'),
            'timings': {str(row['input']): {key: row[key] for key in labels} | {'n': 1} for row in rows},
        }
        save(here / 'interrupted-capacity.json', capacity['capacity-control'])
    checks = {name: quality(name) for name in capacity}
    if interrupted:
        for result in checks.values():
            if 'retrieve-near-full' not in result:
                result['retrieve-near-full'] = {'input': read_optional(here / 'retrieval-expected.json')['retrieve-near-full']['input'],
                                                'passed': False, 'prefill': None, 'finish': 'interrupted'}
    save(here / 'qualification.json', checks)
    winner = False
    if selected and selected != baseline:
        winner = qualifies(capacity.get('capacity-control', {}), capacity.get('capacity-candidate', {}),
                           checks.get('capacity-candidate', {}))
        outcome = ('The screen winner passed native capacity qualification.' if winner
                   else 'The screen winner did not pass native capacity qualification.')
    elif selected:
        outcome = 'No candidate passed screening. The deployed control remains the best verified setting.'
    else:
        outcome = 'The tuning screen did not complete.'
    chosen = 'capacity-candidate' if winner else 'capacity-control'
    command = here / 'arms' / chosen / 'command.json'
    if not command.exists():
        command = here / 'arms/control-start/command.json'
    if command.exists():
        save(here / 'best-config.json', {
            'selection': selected if winner else baseline, 'deployed': not winner,
            'launch': read_optional(command), 'pins': read_optional(here / 'pins.json'),
            'qualification': checks.get(chosen, {}), 'outcome': outcome,
        })
    lines = [
        '# Inkling 2 Mini Abliterated Aggressive at 128K under 16 GiB', '', outcome, '',
        'Maya v1.1.87 ran the deployed UD-Q4_K_XL checkpoint on the RX 9070 XT under ROCm/WSL. Each arm '
        'allocated 131,072 tokens in one FP8 KV slot with drafting off. The board guard sampled every '
        '200 ms with a 16,384 MiB threshold. Promotion required 256 MiB of measured headroom. Windows '
        'power plan and host idleness were checked around each arm.', '',
        '| Fresh control at 3,616 input tokens | Median | n | Reference ceiling |',
        '|---|---:|---:|---:|',
    ]
    for key, label in labels.items():
        ceiling = {'decode': '≈148 tok/s', 'prefill': '≈6,126 tok/s'}.get(key, '—')
        lines.append(f'| {label} | {number(value(initial, 3616, key))} | '
                     f'{value(initial, 3616, "n") or 0} | {ceiling} |')
    lines += ['', '[Plan](PLAN.md) · [Ceiling calculation](THEORY.md) · [Pins](pins.json) · '
               '[Ledger](ledger.jsonl) · [Campaign log](campaign.log)', '', '## Bracketed screening', '',
               'Each arm used six cold 3,616-token requests and two cold 15,904-token requests with a '
               '128-token cap. Decode timing begins after the first streamed token. Prefill comes from '
               'the engine timer. Each metric compares to the faster adjacent control.', '']
    chart_rows = []
    previous = 'control-start'
    summary = {'Maya · deployed control / drafting off': initial}
    for name, _ in levers:
        if name not in records and name + '-control' not in records:
            continue
        decision = decisions.get(name)
        bracket = {f'Leading control · {previous}': records.get(previous, {}),
                   f'Maya · {display_names[name]}': records.get(name, {}),
                   f'Trailing control · {name}': records.get(name + '-control', {})}
        if decision and decision['repeat']:
            bracket[f'Maya · {display_names[name]} repeat'] = records.get(name + '-repeat', {})
            bracket['Final trailing control'] = records.get(name + '-final-control', {})
        description = verdict(decision)
        receipt = card(name, display_names[name], list(bracket), list(bracket.values()), screen_lengths, description)
        lines.append(f'- **{display_names[name]}**. {description} {receipt}')
        summary[f'Maya · {display_names[name]}'] = records.get(name, {})
        if decision and 'change_vs_faster_control_pct' in decision['first']:
            gains = decision['first']['change_vs_faster_control_pct']
            for length, prefix in ((3616, '3.6K'), (15904, '15.9K')):
                for key in ('decode', 'prefill'):
                    chart_rows.append((f'{display_names[name]} · {prefix} {key}', gains[f'{length}/{key}']))
        if decision and decision['accepted']:
            previous = name + '-repeat'
        elif decision and decision['repeat']:
            previous = name + '-final-control'
        else:
            previous = name + '-control'
    if len(decisions) == 3:
        lines += [
            '',
            'The 5,120-token chunk left room for 1,612 resident experts versus 1,692 in the control. '
            'At 15.9K input the recorded expert hit rate fell from 94.73% to 92.10%. '
            '[Control trace](arms/control-start/protocol.log) · [Larger-chunk trace](arms/chunk5120/protocol.log)',
            '',
            'The 960 MiB reserve raised residency to 1,731 experts at a cost of about 190 MiB peak VRAM. '
            'Prefetch raised the short-input expert hit rate from 95.92% to 98.17% and almost halved '
            'decode throughput. The runtime uses an extra routing pass and stream dependencies for each '
            'prefetch prediction. Their individual costs were outside this measurement. '
            '[Smaller-reserve trace](arms/reserve960/protocol.log) · [Prefetch trace](arms/prefetch8/protocol.log)',
        ]
    lines += ['', card('overview', 'Inkling 128K tuning overview', list(summary), list(summary.values()),
                       (3616,), outcome + ' See the bracket cards for adjacent controls.'),
              '', '## Populated context sweep', '',
              'One cold request per populated length at the same 131,072-token allocation.', '',
              '| Populated input | Setting | Decode tok/s | Prefill tok/s | Client TTFT (s) | n |',
              '|---:|---|---:|---:|---:|---:|']
    for length in full_lengths:
        for name, record in capacity.items():
            metrics = ' | '.join(number(value(record, length, key)) for key in labels)
            lines.append(f'| {length:,} | {name} | {metrics} | {value(record, length, "n") or 0} |')
    if capacity:
        lines += ['', card('capacity', 'Inkling populated context sweep', list(capacity), list(capacity.values()),
                           full_lengths, 'Native single-request timings, 128-token output cap. '
                           'The arm was interrupted after the sweep. Its peak is the maximum surviving sample.'
                           if interrupted else 'Native single-request measurements with a 128-token output cap.')]
    if interrupted:
        lines += ['', 'All six throughput samples completed before the run was interrupted. The native arm lacks '
                  'an orderly guard exit receipt, so these samples describe throughput only. '
                  '[Interrupted sweep receipt](interrupted-capacity.json) · [Raw samples](arms/capacity-control/samples.jsonl)']
    lines += ['', '## Native qualification', '',
              '| Setting | Check | Populated input | Result | Prefill tok/s |',
              '|---|---|---:|---|---:|']
    for name, result in checks.items():
        for case, check in result.items():
            lines.append(f'| {name} | {case} | {check["input"]:,} | '
                         f'{("Exact" if check["passed"] else ("Interrupted" if check["finish"] == "interrupted" else "Failed"))} '
                         f'| {number(check["prefill"])} |')
    lines += ['', '[Native exact-answer evidence](qualification.json) · [Selected launch](best-config.json)']
    gateway = read_optional(here / 'gateway-qualification/summary.json')
    if gateway:
        lines += ['', '## Gateway requalification', '',
                  '| Populated input | Exact retrieval | Prefill tok/s | Client TTFT (s) |',
                  '|---:|---|---:|---:|']
        for check in gateway['retrieval']:
            lines.append(f'| {check["input"]:,} | {"Exact" if check["passed"] else "Failed"} | '
                         f'{number(check["prefill"])} | {number(check["ttft"])} |')
        lines += ['', gateway['status'], '', '[Gateway receipts](gateway-qualification/summary.json)']
        for link, label in (('65000.json', 'Half context'), ('129800.json', 'Near-full context'),
                            ('gpu-receipt.json', 'GPU guard'), ('pi-smoke.json', 'Pi tool smoke'),
                            ('first-start.log', 'First startup failure')):
            if (here / 'gateway-qualification' / link).is_file():
                lines.append(f'- [{label}](gateway-qualification/{link})')
        if gateway['retrieval']:
            lines += ['', gateway_card(gateway)]
    state = 'abandoned following an interruption and a later host restart' if interrupted else status.get('state', 'unknown')
    lines += ['', '## Runtime state', '', f'The native Labflow run was {state}. '
              'The port 18893 tuning files were left unchanged.']
    for name, record in records.items():
        if not record['valid']:
            lines.append(f'- {name} exited with code {record["returncode"]}. [Runner log](arms/{name}/runner.log)')
    (here / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    chart(chart_rows)

if __name__ == '__main__':
    main()
