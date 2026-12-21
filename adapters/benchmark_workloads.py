"""Checkpoint and common workload helpers for local benchmark adapters."""

import json
import re
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from autobench_stats import (
    DEFAULT_DELTAS,
    NoiseRegistry,
    evaluate_samples,
    legacy_verdict,
)


def percentile(values, fraction):
    samples = sorted(values)
    if not samples:
        return None
    position = (len(samples) - 1) * fraction
    left = int(position)
    right = min(left + 1, len(samples) - 1)
    return samples[left] + (samples[right] - samples[left]) * (position - left)


def word_error_rate(reference, transcript):
    def words(text):
        return re.findall(r"[\w]+(?:['’][\w]+)?", text.casefold().replace('’', "'"))

    expected, actual = words(reference), words(transcript)
    if not expected:
        raise ValueError('Reference transcript contains no words')
    row = list(range(len(actual) + 1))
    for index, expected_word in enumerate(expected, 1):
        previous, row = row, [index]
        for offset, actual_word in enumerate(actual, 1):
            row.append(min(previous[offset] + 1, row[-1] + 1,
                           previous[offset - 1] + (expected_word != actual_word)))
    return row[-1] / len(expected)


def baseline_spread(rows, metrics):
    return {name: {'median': statistics.median(values), 'min': min(values), 'max': max(values),
                   'samples': values}
            for name, extract in metrics
            if (values := [extract(row) for row in rows])}


def quality_suite_status(
    suite,
    *,
    expected_cases=None,
    expected_retrieval_cells=None,
):
    """Return 'passed', 'failed', or 'unverified' for a quality suite receipt.

    Never treats empty dicts `{}`, zero-scored suites, or `unavailable`/`not_measured`
    statuses as passing. Explicit retrieval or GLB failures always return 'failed'.
    """
    if not isinstance(suite, dict) or not suite:
        return 'unverified'
    retrieval = suite.get('retrieval')
    if isinstance(retrieval, list) and any(not check.get('passed') for check in retrieval):
        return 'failed'
    if 'glb' in suite and suite['glb'].get('passed') is not True:
        return 'failed'
    if suite.get('status') in ('not_measured', 'unavailable', 'incomplete'):
        return 'unverified'
    scored = suite.get('scored')
    passed = suite.get('passed')
    if not isinstance(scored, int) or isinstance(scored, bool) or scored <= 0:
        return 'unverified' if scored in (None, 0) else 'failed'
    if expected_cases is not None:
        exp_set = set(expected_cases)
        if scored < len(exp_set):
            return 'failed'
        cases = suite.get('repair') or suite.get('cases') or []
        if cases:
            got_ids = {c.get('id') or c.get('name') for c in cases if isinstance(c, dict)}
            if not exp_set.issubset(got_ids):
                return 'failed'
    if expected_retrieval_cells is not None:
        if not isinstance(retrieval, list) or len(retrieval) < int(expected_retrieval_cells):
            return 'failed'
    if passed != scored:
        return 'failed'
    return 'passed'


def quality_suite_passed(
    suite,
    *,
    expected_cases=None,
    expected_retrieval_cells=None,
):
    """Return True only when a non-empty quality suite is measured and passes every check."""
    return (
        quality_suite_status(
            suite,
            expected_cases=expected_cases,
            expected_retrieval_cells=expected_retrieval_cells,
        )
        == 'passed'
    )


def judge_bracket(comparisons, *, same_build=False, quality_regressed=False,
                  quality_both_failed=False, headroom_regressed=False, screen_label='screen'):
    """DEPRECATED legacy 3-arm bracket fallback; prefer autobench_stats.evaluate_samples.

    Each item in ``comparisons`` is a tuple:
    ``(name, candidate, before, after, mode, improve_margin, regress_margin)``
    where ``mode`` is ``'higher'``, ``'lower'``, or ``'lower_abs'``.
    """
    if same_build:
        return ('inconclusive',
                f'Same-build baseline repeatability {screen_label}.',
                {'same_build': True, 'improved': [], 'regressed': [], 'metrics': {}})

    improved = []
    regressed = []
    details = {}
    for name, cand, before, after, mode, imp, reg in comparisons:
        if cand is None or before is None or after is None:
            continue
        low, high = min(before, after), max(before, after)
        mid = (before + after) / 2
        if mode == 'higher':
            if low <= 0 or high <= 0:
                continue
            status = 'improved' if cand >= high * (1 + imp) else ('regressed' if cand < low * (1 - reg) else 'parity')
            pct = (cand / mid - 1) * 100
            delta_str = f'{pct:+.1f}%'
        elif mode == 'lower':
            if low <= 0 or high <= 0:
                continue
            status = 'improved' if cand <= low * (1 - imp) else ('regressed' if cand > high * (1 + reg) else 'parity')
            pct = (cand / mid - 1) * 100
            delta_str = f'{pct:+.1f}%'
        elif mode == 'lower_abs':
            status = 'improved' if cand <= low - imp else ('regressed' if cand > high + reg else 'parity')
            delta_str = f'{(cand - mid) * 100:+.1f}pp'
        else:
            raise ValueError(f'Unknown comparison mode: {mode}')
        details[name] = {
            'candidate': round(cand, 4), 'control_min': round(low, 4),
            'control_max': round(high, 4), 'status': status, 'delta': delta_str,
        }
        if status == 'improved':
            improved.append(f'{name} ({delta_str})')
        elif status == 'regressed':
            regressed.append(f'{name} ({delta_str})')

    reasons = []
    if quality_regressed:
        reasons.append('candidate failed quality gate while baseline passed')
    if headroom_regressed:
        reasons.append('candidate failed memory headroom check while controls passed')
    if regressed:
        reasons.append('regressed ' + ', '.join(regressed))

    if reasons:
        verdict = 'regressed'
        reason = f'Regressed in {screen_label}: ' + '; '.join(reasons) + '.'
    elif improved and not quality_both_failed:
        verdict = 'improved'
        reason = f'Improved in {screen_label}: ' + ', '.join(improved) + ' across both bracket controls.'
    elif improved and quality_both_failed:
        verdict = 'inconclusive'
        reason = (f'Faster in {screen_label} ({", ".join(improved)}), '
                  'but both baseline and candidate failed quality checks.')
    else:
        verdict = 'inconclusive'
        summary = ', '.join(f'{name} {info["delta"]}' for name, info in details.items())
        suffix = f' ({summary})' if summary else ''
        reason = f'Within bracket noise band in {screen_label}{suffix}.'

    return verdict, reason, {
        'improved': improved, 'regressed': regressed,
        'quality_regressed': quality_regressed, 'headroom_regressed': headroom_regressed,
        'metrics': details,
    }


def judge_gguf_screen(before, candidate, after, prefill_lengths, *,
                      same_build=False, quality=None, context_size=12288,
                      samples=None, noise_registry=None, host_fp='default',
                      engine='llama.cpp', model_sha='any', effective_match=True,
                      contention_invalid=False):
    cand_headroom = candidate.get('memory', {}).get('full_benchmark_headroom_passed', True)
    ctrl_headroom = all(r.get('memory', {}).get('full_benchmark_headroom_passed', True) for r in (before, after))
    headroom_regressed = ctrl_headroom and not cand_headroom
    quality_regressed = False
    quality_both_failed = False
    if quality and 'candidate' in quality:
        cand_ok = quality_suite_passed(quality['candidate'])
        base_ok = quality_suite_passed(quality['baseline']) if 'baseline' in quality else True
        quality_regressed = base_ok and not cand_ok
        quality_both_failed = (not base_ok) and (not cand_ok)

    if samples is not None:
        ev = evaluate_samples(
            samples,
            noise_registry=noise_registry,
            host_fp=host_fp,
            engine=engine,
            model_sha=model_sha,
            same_build=same_build,
            effective_match=effective_match,
            contention_invalid=contention_invalid,
            quality_regressed=quality_regressed,
            headroom_regressed=headroom_regressed,
        )
        verdict = ev['verdict']['overall']
        reason = '; '.join(ev['verdict']['reasons'])
        return verdict, reason, ev

    decode_d = DEFAULT_DELTAS['decode']['delta']
    prefill_d = DEFAULT_DELTAS['prefill']['delta']
    ttft_d = DEFAULT_DELTAS['ttft']['delta']
    comparisons = [
        ('decode', candidate['c1_decode'], before['c1_decode'], after['c1_decode'], 'higher', 0.05, decode_d),
        ('ttft', candidate['ttft_short_s'], before['ttft_short_s'], after['ttft_short_s'], 'lower', 0.10, max(0.10, ttft_d)),
    ]
    for length in prefill_lengths:
        prefix = f'{length // 1024}K' if length >= 1024 else f'{length}-tok'
        key = str(length)
        comparisons.append((
            f'{prefix} prefill',
            candidate['prefills'][key]['timings']['prompt_per_second'],
            before['prefills'][key]['timings']['prompt_per_second'],
            after['prefills'][key]['timings']['prompt_per_second'],
            'higher', 0.05, prefill_d,
        ))
        if all(r['prefills'][key]['timings'].get('predicted_per_second') for r in (before, candidate, after)):
            comparisons.append((
                f'{prefix} decode',
                candidate['prefills'][key]['timings']['predicted_per_second'],
                before['prefills'][key]['timings']['predicted_per_second'],
                after['prefills'][key]['timings']['predicted_per_second'],
                'higher', 0.05, decode_d,
            ))
    ctx_k = f'{context_size // 1024}K' if context_size >= 1024 else str(context_size)
    return judge_bracket(
        comparisons, same_build=same_build,
        quality_regressed=quality_regressed, quality_both_failed=quality_both_failed,
        headroom_regressed=headroom_regressed, screen_label=f'{ctx_k} GGUF screen',
    )


def judge_audio_screen(before_samples, candidate_samples, after_samples, *,
                       same_revision=False, audio_task='transcription',
                       before_wer=None, candidate_wer=None, after_wer=None):
    def med(rows, field):
        vals = [row[field] for row in rows if field in row and row[field] is not None]
        return statistics.median(vals) if vals else None

    rtf_d = DEFAULT_DELTAS['rtf']['delta']
    fa_d = DEFAULT_DELTAS['first_audio']['delta']
    wer_d = DEFAULT_DELTAS['wer']['delta']
    comparisons = [
        ('RTF', med(candidate_samples, 'rtf'), med(before_samples, 'rtf'),
         med(after_samples, 'rtf'), 'lower', rtf_d, rtf_d),
    ]
    if audio_task == 'synthesis':
        comparisons.append((
            'first audio', med(candidate_samples, 'first_audio_seconds'),
            med(before_samples, 'first_audio_seconds'),
            med(after_samples, 'first_audio_seconds'), 'lower', fa_d, fa_d,
        ))
    if candidate_wer is not None and before_wer is not None and after_wer is not None:
        comparisons.append(('WER', candidate_wer, before_wer, after_wer, 'lower_abs', wer_d, wer_d))
    return judge_bracket(comparisons, same_build=same_revision, screen_label='CPU audio screen')


class Checkpoints:
    def __init__(self, output, contract, allow_resume, write):
        self.output = Path(output)
        self.contract = contract
        self.write = write
        self.records = {}
        self.reused = []
        if allow_resume:
            for path in sorted(self.output.parent.glob('*/probe-checkpoints.json')):
                if path.parent == self.output:
                    continue
                try:
                    status_path = path.parent / '.labflow/status.json'
                    if status_path.is_file() and json.loads(status_path.read_text()).get('state') == 'completed':
                        continue
                    saved = json.loads(path.read_text())
                    if saved['contract'] == contract:
                        self.records.update({key: {'value': entry['value'], 'attempt': entry['attempt']}
                                             for key, entry in saved['records'].items()})
                except (OSError, ValueError, KeyError, TypeError):
                    continue

    def complete(self, name, measure):
        if name in self.records:
            self.reused.append(name)
        else:
            self.records[name] = {'value': measure(), 'attempt': str(self.output)}
        self.write(self.output / 'probe-checkpoints.json',
                   {'contract': self.contract, 'records': self.records, 'reused': self.reused})
        return self.records[name]['value']


REPAIR_TASKS = (
    ('merge_intervals', '''Repair this Python function. It must merge overlapping closed
intervals even if the input is unsorted or empty. Return only Python source
defining merge_intervals(intervals). Do not print anything.
def merge_intervals(intervals):
    return [list(pair) for pair in intervals]''',
     'assert merge_intervals([]) == []\n'
     'assert merge_intervals([(8, 9), (1, 4), (3, 7)]) == [[1, 7], [8, 9]]\n'
     'assert merge_intervals([(2, 3), (1, 2), (-4, -3)]) == [[-4, -3], [1, 3]]'),
    ('first_unique', '''Repair this Python function. It should return the first character
occurring exactly once, or None if there is no such character. Comparison is
case-sensitive. Return only Python source defining first_unique(text).
def first_unique(text):
    return text[0] if text else None''',
     'assert first_unique("") is None\n'
     'assert first_unique("aabcb") == "c"\n'
     'assert first_unique("AaA") == "a"\n'
     'assert first_unique("bbaa") is None\n'
     'assert first_unique("🙂a🙂") == "a"'),
)
