"""Declarative suite executor for suites/*.toml (speed-128k, niah, coding-quick, tool-calling)."""

from __future__ import annotations

import json
import statistics
from typing import Any, Callable

from harness.quality import run_niah_matrix


def _json_equal_typed(actual: Any, expected: Any) -> bool:
    """Type-aware JSON structural equality (rejects bool in place of int, since True == 1 in Python)."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_json_equal_typed(actual[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(_json_equal_typed(a, b) for a, b in zip(actual, expected))
    return actual == expected


def execute_suite(
    suite: dict[str, Any],
    *,
    query_fn: Callable[[str, int], dict[str, Any]],
    prefill_fn: Callable[[int, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute a declarative suite loaded from suites/<name>.toml.

    query_fn(prompt, max_tokens) -> {'text': str, 'ttft_s': float, 'decode_tok_s': float, ...}
    prefill_fn(length, decode_tokens) -> {'prompt_per_second': float, 'predicted_per_second': float, 'ttft_s': float}
    """
    name = suite.get('name', 'unnamed')
    kind = suite.get('kind', 'quality')

    if kind == 'retrieval':
        rows = run_niah_matrix(lambda prompt: query_fn(prompt, 64).get('text', ''), suite)
        passed = sum(1 for r in rows if r['passed'])
        return {
            'suite': name,
            'kind': kind,
            'passed': passed,
            'scored': len(rows),
            'pass_rate': round(passed / max(1, len(rows)), 4),
            'retrieval': rows,
        }

    if kind == 'quality':
        cases = suite.get('cases') or []
        repeats = max(1, int(suite.get('repeats', 1)))
        max_tokens = int(suite.get('max_tokens', 256))
        results: list[dict[str, Any]] = []
        for case in cases:
            cid = case.get('id', 'case')
            prompt = case['prompt']
            rep_passes: list[bool] = []
            last_text = ''
            for _ in range(repeats):
                resp = query_fn(prompt, max_tokens)
                text = str(resp.get('text', ''))
                last_text = text
                ok = True
                if expect_sub := case.get('expect_substring'):
                    ok = ok and (expect_sub in text)
                if case.get('expect_json') or 'expect_json_value' in case:
                    try:
                        parsed = json.loads(text.strip())
                    except ValueError:
                        ok = False
                    else:
                        if 'expect_json_value' in case:
                            ok = ok and _json_equal_typed(parsed, case['expect_json_value'])
                rep_passes.append(ok)
            results.append({
                'id': cid,
                'passed': all(rep_passes),
                'rep_passes': rep_passes,
                'sample_output': last_text[:300],
            })
        passed = sum(1 for r in results if r['passed'])
        return {
            'suite': name,
            'kind': kind,
            'passed': passed,
            'scored': len(results),
            'pass_rate': round(passed / max(1, len(results)), 4),
            'cases': results,
        }

    if kind == 'throughput':
        lengths = [int(l) for l in suite.get('prefill_lengths', [4096, 8192])]
        reps = max(1, int(suite.get('repeats', 3)))
        dec_tok = int(suite.get('context_decode_tokens', 64))
        by_length: dict[str, dict[str, Any]] = {}
        for length in lengths:
            probes = []
            for _ in range(reps):
                if prefill_fn is not None:
                    probes.append(prefill_fn(length, dec_tok))
                else:
                    prompt = ('word ' * max(16, length // 2)).strip()
                    probes.append(query_fn(prompt, dec_tok))
            pps = [p['prompt_per_second'] for p in probes if p.get('prompt_per_second')]
            dps = [p.get('predicted_per_second') or p.get('decode_tok_s') for p in probes if (p.get('predicted_per_second') or p.get('decode_tok_s'))]
            ttfts = [p['ttft_s'] for p in probes if p.get('ttft_s') is not None]
            by_length[str(length)] = {
                'n': len(probes),
                'prefill_tok_s': round(statistics.median(pps), 3) if pps else None,
                'decode_tok_s': round(statistics.median(dps), 3) if dps else None,
                'ttft_s': round(statistics.median(ttfts), 4) if ttfts else None,
            }
        return {
            'suite': name,
            'kind': kind,
            'context_size': suite.get('context_size'),
            'results': by_length,
        }

    raise ValueError(f'Unsupported suite kind: {kind!r}')
