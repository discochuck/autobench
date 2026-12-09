"""Tests for Phase 6: verdict-first reporting, honesty checks, history/drift, and suite execution."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import autobench
from harness.history import ProfileHistory
from harness.reporting import (
    HonestyViolationError,
    render_contention_timeline_svg,
    render_context_scaling_svg,
    render_forest_svg,
    render_single_file_html,
    render_strip_plot_svg,
    render_verdict_markdown,
    render_vram_stack_svg,
    write_verdict_bundle,
)
from harness.suites import execute_suite


def _sample_recipe(*, verdict='slower', effective_match=True, contention_invalid=False):
    return {
        'schema_version': 2,
        'source': 'github.com/ggml-org/llama.cpp',
        'release': 'v1.2.0',
        'revision': 'a' * 40,
        'baseline_revision': 'b' * 40,
        'context_size': 131072,
        'config': {
            'effective_match': effective_match,
            'diffs': [] if effective_match else [{'key': 'flash_attn', 'baseline': 'enabled', 'candidate': 'disabled'}],
        },
        'environment': {
            'platform_kind': 'wsl',
            'os': 'Linux',
            'os_build': 'Win11 26100',
            'kernel': '6.6.36',
            'gpu': {'name': 'RX 9070 XT', 'driver_version': '32.0.1', 'is_display': True},
            'tdr_delay_s': 20,
        },
        'preflight': {
            'vram_total': 16384.0,
            'vram_free': 14000.0,
            'need_vram_estimate': 9000.0,
            'reserve_mib': 1536.0,
            'foreign_vram_by_process': [{'name': 'dwm', 'dedicated_mib': 800.0}],
        },
        'contention': {
            'invalid': contention_invalid,
            'warnings': ['Foreign VRAM changed by 300 MiB across arms'] if contention_invalid else [],
            'per_arm': [{'foreign_vram_max': 900, 'foreign_3d_util_p95': 1.2, 'bench_shared_usage_growth': 0, 'tdr_events': 1 if contention_invalid else 0, 'invalid': contention_invalid, 'invalid_reasons': ['TDR fired'] if contention_invalid else []}],
        },
        'design': {'blocks': 2, 'order': ['baseline', 'candidate', 'candidate', 'baseline'], 'randomization_seed': 42},
        'summary': [
            {
                'metric': 'prefill', 'length': 32768, 'primary': True,
                'baseline': {'median': 900.0, 'iqr': 10.0, 'n_launches': 2, 'n_samples': 6},
                'candidate': {'median': 840.0, 'iqr': 12.0, 'n_launches': 2, 'n_samples': 6},
                'ratio': 0.9333, 'ci_low': 0.91, 'ci_high': 0.96, 'mde': 0.025, 'delta_threshold': 0.03,
                'status': 'slower' if verdict == 'slower' else 'no_change',
            },
            {
                'metric': 'prefill', 'length': 130048, 'primary': True,
                'baseline': {'median': 450.0, 'iqr': 5.0, 'n_launches': 2, 'n_samples': 4},
                'candidate': {'median': 422.0, 'iqr': 6.0, 'n_launches': 2, 'n_samples': 4},
                'ratio': 0.9378, 'ci_low': 0.915, 'ci_high': 0.962, 'mde': 0.028, 'delta_threshold': 0.03,
                'status': 'slower' if verdict == 'slower' else 'no_change',
            },
        ],
        'quality': {'kld_mean': 0.0011, 'kld_p99': 0.012, 'top1_agreement': 0.996, 'ppl_ratio': 1.0004},
        'verdict': {'overall': verdict, 'reasons': ['prefill@32768 slower (-6.7%)'], 'mde_note': 'Primary max MDE: 2.8%'},
        'lease': {'kind': 'local'},
    }


class ReportingTests(unittest.TestCase):
    def test_honesty_rules_reject_dishonest_payloads(self):
        # Missing environment
        bad_env = _sample_recipe()
        bad_env['environment'] = {}
        with self.assertRaises(HonestyViolationError):
            render_verdict_markdown(bad_env)

        # Bare delta without CI
        bad_ci = _sample_recipe()
        bad_ci['summary'][0]['ci_low'] = None
        with self.assertRaises(HonestyViolationError):
            render_verdict_markdown(bad_ci)

        # no_change without MDE
        bad_mde = _sample_recipe(verdict='no_change')
        bad_mde['summary'][0]['mde'] = 0
        with self.assertRaises(HonestyViolationError):
            render_verdict_markdown(bad_mde)

        # Mismatched effective config must be blocked
        bad_eff = _sample_recipe(verdict='faster', effective_match=False)
        with self.assertRaises(HonestyViolationError):
            render_verdict_markdown(bad_eff)

    def test_markdown_svgs_and_single_file_html_no_js_no_cdn(self):
        rec = _sample_recipe(verdict='slower')
        samples = [
            {'arm': 'baseline', 'launch': 1, 'metric': 'prefill', 'length': 32768, 'value': 901.0},
            {'arm': 'candidate', 'launch': 2, 'metric': 'prefill', 'length': 32768, 'value': 840.0},
        ]
        md = render_verdict_markdown(rec)
        self.assertIn('SLOWER', md)
        self.assertIn('KLD mean', md)
        self.assertIn('MDE', md)
        self.assertIn('autobench rerun', md)

        self.assertIn('<svg', render_forest_svg(rec['summary']))
        self.assertIn('allocated ctx: 131072', render_context_scaling_svg(rec['summary'], allocated_ctx=131072))
        self.assertIn('<svg', render_strip_plot_svg(samples))
        self.assertIn('VRAM Headroom', render_vram_stack_svg(rec['preflight']))
        # Clean run omits contention timeline SVG
        self.assertEqual(render_contention_timeline_svg(rec['contention']), '')

        html = render_single_file_html(rec, samples=samples)
        self.assertIn('<svg', html)
        self.assertNotIn('<script', html.lower())
        self.assertNotIn('https://', html.lower())

        # Invalid run suppresses headline deltas and renders contention timeline
        rec_inv = _sample_recipe(verdict='invalid', contention_invalid=True)
        md_inv = render_verdict_markdown(rec_inv)
        self.assertIn('INVALID', md_inv)
        self.assertNotIn('## Key Deltas', md_inv)
        self.assertIn('Contention Alert Timeline', render_contention_timeline_svg(rec_inv['contention']))

        # Blocked run shows config diff
        rec_blk = _sample_recipe(verdict='blocked', effective_match=False)
        md_blk = render_verdict_markdown(rec_blk)
        self.assertIn('BLOCKED', md_blk)
        self.assertIn('flash_attn', md_blk)

        with tempfile.TemporaryDirectory() as tmp:
            bundle = write_verdict_bundle(tmp, rec, samples=samples)
            for p in bundle.values():
                self.assertTrue(p.is_file())


class HistoryAndDriftTests(unittest.TestCase):
    def test_cusum_slow_drift_ewma_canary_and_reanchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            hist = ProfileHistory(Path(tmp) / 'history.json')
            # Four consecutive -1.1% slowdowns vs anchor (each small, cumulative > 3%)
            for i, ratio in enumerate((0.990, 0.980, 0.972, 0.962), 1):
                entry = hist.record_release(
                    revision=f'{i}' * 40,
                    label=f'v1.{i}.0',
                    anchor_revision='0' * 40,
                    metrics_ratio_vs_anchor={'prefill@32768': ratio},
                    metrics_ci_vs_anchor={'prefill@32768': (ratio - 0.01, ratio + 0.01)},
                )
            self.assertTrue(entry['cusum_alarms']['prefill@32768']['alarm'])
            self.assertEqual(entry['cusum_alarms']['prefill@32768']['direction'], 'slower')

            # EWMA canary detects sudden hardware/driver shift
            hist.record_aa_canary(metric='prefill@32768', absolute_median=900.0, sigma_abs=5.0)
            hist.record_aa_canary(metric='prefill@32768', absolute_median=898.0, sigma_abs=5.0)
            c3 = hist.record_aa_canary(metric='prefill@32768', absolute_median=820.0, sigma_abs=5.0)
            self.assertTrue(c3['environment_drift_alarm'])

            # Overlap re-anchoring chains ratios and widens CI
            old_ci = hist.data['releases'][-1]['ci_vs_anchor']['prefill@32768']
            hist.reanchor(
                new_anchor_revision='9' * 40,
                overlap_ratios={'prefill@32768': 0.962},
                overlap_ci={'prefill@32768': (0.952, 0.972)},
            )
            self.assertAlmostEqual(hist.data['releases'][-1]['ratio_vs_anchor']['prefill@32768'], 1.0, places=3)
            new_ci = hist.data['releases'][-1]['ci_vs_anchor']['prefill@32768']
            self.assertGreater(new_ci[1] - new_ci[0], old_ci[1] - old_ci[0])
            hist.save()
            self.assertTrue((Path(tmp) / 'history.json').is_file())


class SuiteExecutionTests(unittest.TestCase):
    def test_all_four_shipped_suites_execute(self):
        import re

        def fake_query(prompt: str, max_tokens: int):
            if 'merge_intervals' in prompt:
                return {'text': 'def merge_intervals(x): return x', 'ttft_s': 0.1, 'decode_tok_s': 60.0}
            if 'SQL' in prompt:
                return {'text': 'SELECT customer_id FROM orders ORDER BY total DESC LIMIT 5;', 'ttft_s': 0.1, 'decode_tok_s': 60.0}
            if 'valid JSON' in prompt:
                return {'text': '{"status":"ok","items":[1,2,3]}', 'ttft_s': 0.1, 'decode_tok_s': 60.0}
            if m := re.search(r'verification code is ([A-Z0-9]{8})\.', prompt):
                return {'text': m.group(1), 'ttft_s': 0.2, 'decode_tok_s': 50.0}
            return {'text': 'ok', 'ttft_s': 0.15, 'decode_tok_s': 55.0}

        r_code = execute_suite(autobench.load_suite('coding-quick'), query_fn=fake_query)
        self.assertEqual(r_code['passed'], r_code['scored'])
        self.assertGreater(r_code['scored'], 0)

        r_tool = execute_suite(autobench.load_suite('tool-calling'), query_fn=fake_query)
        self.assertEqual(r_tool['passed'], r_tool['scored'])

        niah = {**autobench.load_suite('niah'), 'context_lengths': [256, 512]}
        r_niah = execute_suite(niah, query_fn=fake_query)
        self.assertEqual(r_niah['passed'], r_niah['scored'])

        spd = {**autobench.load_suite('speed-128k'), 'prefill_lengths': [4096, 32768], 'repeats': 2}
        r_spd = execute_suite(
            spd,
            query_fn=fake_query,
            prefill_fn=lambda l, d: {'prompt_per_second': 1000.0, 'predicted_per_second': 50.0, 'ttft_s': 0.4},
        )
        self.assertEqual(r_spd['results']['32768']['prefill_tok_s'], 1000.0)


if __name__ == '__main__':
    unittest.main()
