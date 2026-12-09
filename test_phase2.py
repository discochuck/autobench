"""Tests for Phase 2: central stats engine, noise registry, calibration, and Monte Carlo power/FPR."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import autobench
from autobench_stats import (
    NoiseRegistry,
    abba_design,
    compute_mde,
    evaluate_samples,
    flag_outliers_mad,
    hierarchical_bootstrap_ratio_ci,
    holm_bonferroni,
    mann_whitney_u_exact,
    reps_for_length,
    t_critical_95,
)


def _synth_samples(
    rng: random.Random,
    *,
    blocks: int,
    metrics: list[tuple[str, int, float, float]],
    effect_map: dict[tuple[str, int], float] | None = None,
) -> list[dict]:
    """Generate synthetic ABBA samples with launch-level log-normal sigma and rep-level noise.

    metrics: list of (metric_name, length, base_mean, sigma_launch)
    effect_map: optional (metric_name, length) -> true ratio (e.g. 0.94 for -6%)
    """
    effect_map = effect_map or {}
    design = abba_design(blocks=blocks, seed=42)
    samples = []
    for item in design['schedule']:
        arm = item['arm']
        launch = item['launch']
        block = item['block']
        for m_name, length, base_val, sigma_l in metrics:
            _, n_reps = reps_for_length(length)
            ratio = effect_map.get((m_name, length), 1.0) if arm == 'candidate' else 1.0
            launch_mean = base_val * ratio * math.exp(rng.gauss(0.0, sigma_l))
            for rep in range(1, n_reps + 1):
                val = launch_mean * math.exp(rng.gauss(0.0, sigma_l * 0.25))
                samples.append({
                    'arm': arm,
                    'launch': launch,
                    'block': block,
                    'metric': m_name,
                    'unit': 'tok/s',
                    'length': length,
                    'rep': rep,
                    'value': val,
                    'source': 'server',
                    'prompt_n': length,
                    'cache_n': 0,
                    'predicted_n': 128,
                })
    return samples


class StatisticalPrimitivesTests(unittest.TestCase):
    def test_t_table_matches_known_quantiles(self):
        self.assertAlmostEqual(t_critical_95(1), 12.7062, places=3)
        self.assertAlmostEqual(t_critical_95(3), 3.1824, places=3)
        self.assertAlmostEqual(t_critical_95(10), 2.2281, places=3)
        self.assertAlmostEqual(t_critical_95(22), 2.0754, places=2)  # interpolated between 20 and 25
        self.assertAlmostEqual(t_critical_95(1000), 1.96, places=2)

    def test_mann_whitney_u_exact_tabulated_and_min_launch_guard(self):
        # Refuses < 4 launches per arm
        self.assertIsNone(mann_whitney_u_exact([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))
        # 4 vs 4 completely separated: exact two-sided p = 2 / C(8,4) = 2/70 = 0.0285714
        res4 = mann_whitney_u_exact([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])
        self.assertIsNotNone(res4)
        self.assertEqual(res4['u'], 0.0)
        self.assertEqual(res4['method'], 'exact')
        self.assertAlmostEqual(res4['p_value'], 2.0 / 70.0, places=6)
        # 5 vs 5 completely separated: 2 / C(10,5) = 2/252 = 0.0079365
        res5 = mann_whitney_u_exact([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
        self.assertAlmostEqual(res5['p_value'], 2.0 / 252.0, places=6)

    def test_holm_bonferroni_exact(self):
        adj = holm_bonferroni({'a': 0.01, 'b': 0.04, 'c': 0.03, 'd': 0.20})
        self.assertAlmostEqual(adj['a'], 0.04, places=6)
        self.assertAlmostEqual(adj['c'], 0.09, places=6)
        self.assertAlmostEqual(adj['b'], 0.09, places=6)  # monotone running max
        self.assertAlmostEqual(adj['d'], 0.20, places=6)

    def test_hierarchical_bootstrap_and_outliers_and_design(self):
        b = [[100.0, 101.0, 99.0] for _ in range(5)]
        c = [[108.0, 109.0, 107.0] for _ in range(5)]
        lo, hi = hierarchical_bootstrap_ratio_ci(b, c, n_boot=500, seed=7)
        self.assertGreater(lo, 1.05)
        self.assertLess(hi, 1.11)

        self.assertEqual(flag_outliers_mad([10.0, 10.1, 9.9, 10.0, 50.0]), [4])
        des = abba_design(blocks=2, seed=42)
        self.assertEqual(des['order'], ['baseline', 'candidate', 'candidate', 'baseline'])
        self.assertEqual(reps_for_length(32768), (1, 3))
        self.assertEqual(reps_for_length(130048), (1, 2))
        self.assertAlmostEqual(compute_mde(0.01, 4), math.exp(2.801585 * math.sqrt(2) * 0.01 / 2) - 1, places=4)


class NoiseRegistryAndCalibrationTests(unittest.TestCase):
    def test_registry_staleness_and_uncalibrated_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = NoiseRegistry(Path(tmp) / 'noise-registry.json')
            fp1 = {'driver_version': '32.0.1', 'os_build': '26100'}
            fp2 = {'driver_version': '32.0.2', 'os_build': '26100'}
            reg.record_aa_launch_medians('h1', 'llama', 'm1', 'prefill', 32768, [1000.0, 1010.0, 995.0], fingerprint_details=fp1)
            reg.save()
            loaded = NoiseRegistry(Path(tmp) / 'noise-registry.json')
            sig, stale = loaded.lookup('h1', 'llama', 'm1', 'prefill', 32768, current_fingerprint=fp1)
            self.assertIsNotNone(sig)
            self.assertFalse(stale)
            _, stale2 = loaded.lookup('h1', 'llama', 'm1', 'prefill', 32768, current_fingerprint=fp2)
            self.assertTrue(stale2)

            # Uncalibrated run caps verdict at inconclusive
            rng = random.Random(1)
            samples = _synth_samples(rng, blocks=2, metrics=[('prefill', 32768, 1000.0, 0.005)],
                                     effect_map={('prefill', 32768): 0.90})
            ev = evaluate_samples(samples, noise_registry=None)
            self.assertEqual(ev['verdict']['overall'], 'inconclusive')
            self.assertTrue(any('uncalibrated' in r for r in ev['verdict']['reasons']))

    def test_calibrate_cli_and_worker_updates_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state'
            state.mkdir()
            db = autobench.open_db(state / 'state.sqlite')
            self.addCleanup(db.close)
            cfg = {
                'profiles': [{
                    'watch': 'github.com/ggml-org/llama.cpp',
                    'source': r'github\.com/ggml-org/llama\.cpp',
                    'command': ['/usr/bin/true'],
                    'use_labflow': False,
                    'baseline': {'revision': 'a' * 40, 'model_sha256': 'b' * 64},
                }]
            }
            ns = type('Args', (), {'profile': 'llama.cpp', 'blocks': 2})()
            autobench.cmd_calibrate(db, cfg, ns)
            row = db.execute('SELECT state FROM jobs').fetchone()
            self.assertEqual(row[0], 'queued')

            def fake_run(argv, **kwargs):
                out = Path(argv[-1])
                samples = _synth_samples(random.Random(3), blocks=2, metrics=[('prefill', 32768, 1000.0, 0.01)])
                (out / 'result.json').write_text(json.dumps({'verdict': 'inconclusive', 'samples': samples}))

            with patch('autobench._collect_environment', return_value={'platform_kind': 'test', 'gpu': {'driver_version': '1'}}), \
                 patch('autobench.labflow_recovery_pending', return_value=False), \
                 patch('autobench._make_local_lease', lambda st, g, **kw: autobench.LocalLease(st, g, port_probe=lambda _: False)), \
                 patch('autobench._run_managed', side_effect=fake_run):
                autobench.run_job(db, state)
            reg_path = state / 'noise-registry.json'
            self.assertTrue(reg_path.is_file())
            self.assertTrue(len(json.loads(reg_path.read_text())) >= 1)


class MonteCarloAcceptanceTests(unittest.TestCase):
    def test_aa_false_alarm_rate_under_5_percent_and_6pct_regression_power_over_80_percent(self):
        metrics = [
            ('prefill', 4096, 1200.0, 0.010),
            ('prefill', 32768, 900.0, 0.012),
            ('decode', 32768, 42.0, 0.012),
            ('prefill', 130048, 450.0, 0.012),
            ('decode', 4096, 65.0, 0.010),
            ('ttft', 4096, 0.45, 0.018),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            reg = NoiseRegistry(Path(tmp) / 'reg.json')
            for m_name, length, _, sig in metrics:
                key = NoiseRegistry.make_key('h', 'eng', 'm', m_name, length)
                reg.entries[key] = {'sigma_launch': sig, 'n_aa_runs': 10, 'fingerprint_details': {}}

            # 1,000 simulated A/A screens at k=2 blocks -> false-'slower' rate <= 5%
            rng_aa = random.Random(12345)
            false_slower = 0
            n_trials = 1000
            for _ in range(n_trials):
                s = _synth_samples(rng_aa, blocks=2, metrics=metrics)
                ev = evaluate_samples(s, noise_registry=reg, host_fp='h', engine='eng', model_sha='m')
                if ev['verdict']['overall'] == 'slower':
                    false_slower += 1
            fpr = false_slower / n_trials
            self.assertLessEqual(fpr, 0.05, f'A/A false-slower rate {fpr:.3f} exceeded 5%')

            # Synthetic 6% regression at k=4 blocks (sigma=0.015) -> detection power >= 80%
            reg_pow = NoiseRegistry(Path(tmp) / 'reg2.json')
            reg_pow.entries[NoiseRegistry.make_key('h', 'eng', 'm', 'prefill', 32768)] = {
                'sigma_launch': 0.015, 'n_aa_runs': 10, 'fingerprint_details': {}
            }
            rng_pow = random.Random(54321)
            detected = 0
            n_pow = 400
            for _ in range(n_pow):
                s = _synth_samples(
                    rng_pow,
                    blocks=4,
                    metrics=[('prefill', 32768, 900.0, 0.015)],
                    effect_map={('prefill', 32768): 0.94},
                )
                ev = evaluate_samples(s, noise_registry=reg_pow, host_fp='h', engine='eng', model_sha='m')
                if ev['verdict']['overall'] == 'slower':
                    detected += 1
            power = detected / n_pow
            self.assertGreaterEqual(power, 0.80, f'6% regression power {power:.3f} below 80%')


if __name__ == '__main__':
    unittest.main()
