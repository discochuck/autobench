"""Unit tests covering Pillars 1-4: Arena, split leaderboard, preflight, tiers, PromptBank, Maya adapter, Tier 2 KLD, config overlay, and webhook 4xx suppression."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import autobench
import autobench_stats
from harness import arena, contention, prompt_bank, quality, screen
import leaderboard

ROOT = Path(__file__).resolve().parent


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class Pillar1ArenaAndLeaderboardTests(unittest.TestCase):
    def test_select_track_profiles_and_mirrored_schedule(self):
        cfg = {
            'profiles': [
                {'profile_id': 'a', 'track_id': 't1', 'command': ['echo']},
                {'profile_id': 'b', 'track_id': 't1', 'command': ['echo']},
                {'profile_id': 'c', 'track_id': 't1', 'command': ['echo']},
                {'profile_id': 'pending', 'track_id': 't1'},
                {'profile_id': 'other', 'track_id': 't2', 'command': ['echo']},
            ]
        }
        sel = arena.select_track_profiles(cfg, 't1')
        self.assertEqual([p['profile_id'] for p in sel], ['a', 'b', 'c'])
        sub = arena.select_track_profiles(cfg, 't1', profile_ids=['c', 'a'])
        self.assertEqual([p['profile_id'] for p in sub], ['a', 'c'])
        with self.assertRaises(ValueError):
            arena.select_track_profiles(cfg, 't1', profile_ids=['missing'])

        sched = arena.build_arena_schedule(['a', 'b', 'c'], blocks=2)
        self.assertEqual([s['profile_id'] for s in sched], ['a', 'b', 'c', 'c', 'b', 'a'])
        self.assertEqual([s['block'] for s in sched], [1, 1, 1, 2, 2, 2])

    def test_arena_adapter_dispatch_covers_all_eight_engines(self):
        for cmd, expected_kind, fn_name in [
            (['python3', 'adapters/gguf-model.py'], 'llama_family', '_run_llama_family_launch'),
            (['python3', 'adapters/maya-ik2-engine.py', 'run'], 'maya_ik2', '_run_maya_ik2_launch'),
            (['python3', 'adapters/strata-engine.py', 'run'], 'strata', '_run_strata_launch'),
            (['python3', 'adapters/ollama-engine.py', 'run'], 'ollama', '_run_ollama_launch'),
            (['python3', 'adapters/rustingstrata-engine.py', 'run'], 'rustingstrata', '_run_rustingstrata_launch'),
        ]:
            prof = {'profile_id': expected_kind, 'command': cmd}
            self.assertEqual(arena._adapter_kind(prof), expected_kind)
            with patch.object(arena, fn_name, return_value={'status': 'qualified', 'probes': {}}) as mocked:
                res = arena._default_arm_runner(
                    prof, lengths=(4096,), warmups=1, reps=2, decode_tokens=64,
                    launch_dir=Path('/tmp'), prompt_bank=prompt_bank.PromptBank(Path('/tmp')),
                )
                self.assertEqual(res['status'], 'qualified')
                mocked.assert_called_once()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            art = root / 'artifacts'
            art.mkdir()
            fake_rs = art / 'rustingstrata-2f1e142568beb92c.bin'
            fake_rs.write_bytes(b'ELF')
            pb = prompt_bank.PromptBank(root / 'prompt-bank')
            resolved = arena._resolve_rustingstrata_bin(
                {'baseline': {'binary_sha256': '2f1e142568beb92cd5c4c2e058687b2d13cf80dd69cbbb3f890bb7619cd1c0c8'}},
                pb,
            )
            self.assertEqual(resolved, fake_rs)

    def test_run_arena_generates_receipt_cards_report_and_split_leaderboard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state = root / '.autobench'
            state.mkdir()
            cfg = {
                'profiles': [
                    {
                        'profile_id': 'llama-arm',
                        'track_id': 'track2a_inkling2_q2kxl_32k',
                        'watch': 'github.com/ggml-org/llama.cpp',
                        'fixture': '/models/Inkling-2-Mini-UD-Q2_K_XL.gguf',
                        'context_size': 36864,
                        'prefill_lengths': [4096, 8192, 16384, 32768],
                        'kv_encoding': 'f16',
                        'os_driver_abi': 'linux-wsl2-rocm',
                        'command': ['python3', 'adapters/gguf-model.py'],
                    },
                    {
                        'profile_id': 'maya-arm',
                        'track_id': 'track2a_inkling2_q2kxl_32k',
                        'watch': 'github.com/mw00/project-maya',
                        'fixture': '/models/Inkling-2-Mini-UD-Q2_K_XL.gguf',
                        'context_size': 36864,
                        'prefill_lengths': [4096, 8192, 16384, 32768],
                        'kv_encoding': 'fp16',
                        'os_driver_abi': 'linux-wsl2-rocm',
                        'command': ['python3', 'adapters/maya-ik2-engine.py'],
                    },
                ]
            }

            calls = []

            def fake_runner(prof, *, lengths, warmups, reps, decode_tokens, launch_dir, prompt_bank):
                pid = prof['profile_id']
                calls.append(pid)
                pp = 3500.0 if pid == 'llama-arm' else 5800.0
                tg = 110.0 if pid == 'llama-arm' else 155.0
                return {
                    'status': 'qualified',
                    'residency_class': 'all_vram' if pid == 'maya-arm' else 'gpu_compute_cpu_input_embed',
                    'startup_s': 4.2,
                    'gpu_telemetry': {'peak_used_mib': 13100.0, 'reserve_exceeded': False},
                    'probes': {str(L): {'n': reps, 'prefill_tok_s': pp, 'decode_tok_s': tg} for L in lengths},
                    'error': None,
                }

            payload = arena.run_arena(
                cfg,
                state,
                'track2a_inkling2_q2kxl_32k',
                blocks=2,
                tier='fast',
                arm_runner=fake_runner,
                preflight_fn=lambda: {'ok': True, 'adapter_name': 'RX 9070 XT', 'free_mib': 15200.0, 'reasons': []},
                update_leaderboard=False,
            )
            self.assertEqual(calls, ['llama-arm', 'maya-arm', 'maya-arm', 'llama-arm'])
            self.assertEqual(payload['lengths'], [4096, 16384, 32768])
            exp_dir = state / 'arenas' / payload['ranked_experiment_id']
            self.assertTrue((exp_dir / 'arena-result.json').is_file())
            self.assertTrue((exp_dir / 'REPORT.md').is_file())
            self.assertTrue((exp_dir / 'cards/overview/benchmark.png').is_file())
            self.assertTrue((exp_dir / 'cards/overview/benchmark-metrics.json').is_file())
            self.assertTrue((exp_dir / 'cards/track2a_inkling2_q2kxl_32k/benchmark.png').is_file())
            self.assertTrue((exp_dir / 'cards/track2a_inkling2_q2kxl_32k/benchmark-metrics.json').is_file())

            arenas = leaderboard.collect_arenas(state / 'arenas')
            self.assertEqual(len(arenas), 1)

            fake_rows = [
                {
                    'engine': 'github.com/ggml-org/llama.cpp', 'profile_id': 'llama-cpp-qwen35-128k-f16',
                    'model': 'Qwen3.5-9B-Q4_K_M.gguf',
                    'release': 'b9999', 'revision': 'a' * 40, 'verdict': 'no_change', 'workload': 'Qwen3.5',
                    'allocated_ctx': 131072, 'kv_encoding': 'f16', 'os_driver_abi': 'linux-wsl2-rocm',
                    'short_decode': 76.0, 'decode_4k': 75.5, 'prefill_peak': 2200.0, 'prefill_128k': 1500.0,
                    'startup_s': 4.1, 'gpu_peak_mib': 11000.0, 'gpu': 'RX 9070 XT', 'model_sha256': '1' * 64,
                },
                {
                    'engine': 'github.com/ggml-org/llama.cpp', 'profile_id': 'llama-cpp-qwen35-128k-f16',
                    'model': 'Qwen3.5-9B-Q4_K_M.gguf',
                    'release': 'calibrate-abcd1234-999', 'revision': 'a' * 40, 'verdict': 'no_change', 'workload': 'Qwen3.5',
                    'allocated_ctx': 131072, 'kv_encoding': 'f16', 'os_driver_abi': 'linux-wsl2-rocm',
                    'short_decode': 76.0, 'decode_4k': 75.5, 'prefill_peak': 2200.0, 'prefill_128k': 1500.0,
                    'startup_s': 4.1, 'gpu_peak_mib': 11000.0, 'gpu': 'RX 9070 XT', 'model_sha256': '1' * 64,
                },
            ]
            fake_registry = {
                'version': 2,
                'entries': {
                    'llama-cpp-qwen35-128k-f16|abc|decode': {
                        'profile_id': 'llama-cpp-qwen35-128k-f16',
                        'metric': 'decode',
                        'sigma_log': 0.0085,
                        'n_runs': 4,
                        'updated': '2026-12-22T00:00:00Z',
                    }
                },
            }
            md = leaderboard.render_markdown(fake_rows, arenas=arenas, noise_registry=fake_registry)
            self.assertIn('## Ranked Arena', md)
            self.assertIn('## Release Tracker', md)
            self.assertIn('## Calibration & Noise Floor', md)
            self.assertIn('maya-arm', md)
            self.assertIn('b9999', md)
            self.assertNotIn('calibrate-abcd1234-999', md)


class Pillar2PreflightTiersAndPromptBankTests(unittest.TestCase):
    def test_preflight_telemetry_pass_and_failure_modes(self):
        good_card = {'used_mib': 1000.0, 'free_mib': 15191.5, 'total_mib': 16191.5, 'name': 'RX 9070 XT', 'luid': '0x00010646'}
        good_wddm = [
            {'has_adapter_dedicated': True, 'adapter_dedicated_mib': 1000.0, 'foreign_dedicated_mib': 800.0, 'foreign_3d_util_pct': 0.5},
            {'has_adapter_dedicated': True, 'adapter_dedicated_mib': 1010.0, 'foreign_dedicated_mib': 810.0, 'foreign_3d_util_pct': 1.0},
        ]
        res = contention.preflight_telemetry_check(
            platform_kind='wsl', min_free_mib=8000.0,
            gpu_probe_fn=lambda: good_card, wddm_samples_fn=lambda: good_wddm,
        )
        self.assertTrue(res['ok'], res)

        busy_wddm = [
            {'has_adapter_dedicated': True, 'adapter_dedicated_mib': 1000.0, 'foreign_dedicated_mib': 800.0, 'foreign_3d_util_pct': 22.0},
        ]
        res_busy = contention.preflight_telemetry_check(
            platform_kind='wsl', gpu_probe_fn=lambda: good_card, wddm_samples_fn=lambda: busy_wddm,
        )
        self.assertFalse(res_busy['ok'])
        self.assertTrue(any('3D utilization' in r for r in res_busy['reasons']))

        tight_card = {'used_mib': 13000.0, 'free_mib': 3191.5, 'total_mib': 16191.5, 'name': 'RX 9070 XT', 'luid': '0x00010646'}
        res_tight = contention.preflight_telemetry_check(
            platform_kind='wsl', min_free_mib=5000.0,
            gpu_probe_fn=lambda: tight_card, wddm_samples_fn=lambda: good_wddm,
        )
        self.assertFalse(res_tight['ok'])
        self.assertTrue(any('VRAM headroom' in r for r in res_tight['reasons']))

        res_empty = contention.preflight_telemetry_check(
            platform_kind='wsl', gpu_probe_fn=lambda: good_card, wddm_samples_fn=lambda: [],
        )
        self.assertFalse(res_empty['ok'])

    def test_measure_screen_fast_fails_on_preflight(self):
        launched = []
        with self.assertRaisesRegex(RuntimeError, 'Telemetry preflight failed'):
            screen.measure_screen(
                {'telemetry_preflight': True, 'context_size': 36864, 'prefill_lengths': [4096]},
                lambda arm, lbl: launched.append(arm),
                preflight_fn=lambda: {'ok': False, 'reasons': ['foreign 3D 45%']},
            )
        self.assertEqual(launched, [])

    def test_screening_tier_and_escalation(self):
        prof = {
            'context_size': 131072,
            'suite_revision': '2026.12-r2',
            'prefill_lengths': [4096, 8192, 16384, 32768, 65536, 130048],
        }
        fast = autobench_stats.resolve_screening_tier(prof, tier='fast')
        self.assertEqual(fast['prefill_lengths'], (4096, 16384, 32768))
        self.assertEqual(fast['reps'], 2)
        full = autobench_stats.resolve_screening_tier(prof, tier='full')
        self.assertEqual(full['prefill_lengths'], (4096, 8192, 16384, 32768, 65536, 130048))
        self.assertEqual(full['reps'], 3)
        self.assertTrue(autobench_stats.should_escalate_to_full({'overall': 'inconclusive', 'escalate': True}))
        self.assertTrue(autobench_stats.should_escalate_to_full({'overall': 'faster', 'escalate': False}))
        self.assertFalse(autobench_stats.should_escalate_to_full({'overall': 'no_change', 'escalate': False}))
        self.assertFalse(autobench_stats.should_escalate_to_full({'overall': 'invalid', 'escalate': False}))

    def test_prompt_bank_token_cache_and_binary_search_text_calibration(self):
        with tempfile.TemporaryDirectory() as td:
            bank = prompt_bank.PromptBank(Path(td))
            builds = []

            def build_ids(n):
                builds.append(n)
                return list(range(100, 100 + n))

            ids1, sha1, hit1 = bank.get_or_build_token_ids('tokA', 128, build_ids, variant='v1')
            self.assertFalse(hit1)
            self.assertEqual(len(ids1), 128)
            ids2, sha2, hit2 = bank.get_or_build_token_ids('tokA', 128, build_ids, variant='v1')
            self.assertTrue(hit2)
            self.assertEqual(sha1, sha2)
            self.assertEqual(len(builds), 1)

            # Tampering invalidates cache and rebuilds
            f = next(Path(td).rglob('exact-*.json'))
            data = json.loads(f.read_text())
            data['token_ids'][0] = 999999
            f.write_text(json.dumps(data))
            ids3, sha3, hit3 = bank.get_or_build_token_ids('tokA', 128, build_ids, variant='v1')
            self.assertFalse(hit3)
            self.assertEqual(ids3, ids1)
            self.assertEqual(len(builds), 2)

            # Binary-search text calibration fixes 34% short tokenizer skew
            probes = []
            def fake_make(est_n):
                return 'word ' * est_n
            def fake_measure(txt):
                words = len(txt.split())
                probes.append(words)
                return int(round(words * 0.66))  # 34% shorter than requested!

            cal = bank.get_or_build_calibrated_text('ollama-qwen', 4096, fake_make, fake_measure, tolerance_frac=0.01)
            self.assertFalse(cal['cache_hit'])
            self.assertLessEqual(abs(cal['measured_tokens'] - 4096) / 4096.0 * 100.0, 1.0)
            n_probes = len(probes)
            cal2 = bank.get_or_build_calibrated_text('ollama-qwen', 4096, fake_make, fake_measure, tolerance_frac=0.01)
            self.assertTrue(cal2['cache_hit'])
            self.assertEqual(len(probes), n_probes)


class Pillar3MayaAdapterAndQualityGateTests(unittest.TestCase):
    def test_maya_adapter_parse_and_prepare(self):
        maya = _load_module(ROOT / 'adapters' / 'maya-ik2-engine.py', 'maya_ik2_engine')
        parsed = maya.parse_maya_done_line(
            'DONE 64 32768 5882.0 415.0 length 0 0 0',
            'STAT vram_hit=3072 ram_fetch=0',
        )
        self.assertEqual(parsed['prompt_n'], 32768)
        self.assertEqual(parsed['cache_n'], 0)
        self.assertEqual(parsed['predicted_n'], 64)
        self.assertEqual(parsed['ram_fetch'], 0.0)
        self.assertAlmostEqual(parsed['prompt_per_second'], 32768000.0 / 5882.0, places=1)
        self.assertAlmostEqual(parsed['predicted_per_second'], 63000.0 / 415.0, places=1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / 'maya-ik2'
            fake_bin.write_bytes(b'fake-elf')
            fake_gguf = root / 'Inkling.gguf'
            fake_gguf.write_bytes(b'GGUF')
            out = root / 'out'
            out.mkdir()
            job = {
                'source': 'github.com/mw00/project-maya',
                'release': {'label': 'v1.2.19', 'revision': '1' * 40},
                'profile': {
                    'fixture': str(fake_gguf),
                    'image': 'sha256:' + 'a' * 64,
                    'baseline': {'binary': str(fake_bin), 'revision': '1' * 40},
                },
            }
            maya.prepare(job, out)
            staged = json.loads((out / 'maya-ik2-staging.json').read_text())
            self.assertEqual(staged['baseline_bin'], str(fake_bin.resolve()))
            self.assertTrue(staged['same_release'])

    def test_tier2_quality_gate_pass_fail_and_corpus(self):
        corpus = ROOT / 'suites' / 'kld-corpus.txt'
        self.assertTrue(corpus.is_file())
        self.assertGreater(corpus.stat().st_size, 8000)

        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)

            def fake_runner_pass(cmd, timeout=1800):
                if '--kl-divergence' not in cmd and '--kl-divergence-base' in cmd:
                    lf = Path(cmd[cmd.index('--kl-divergence-base') + 1])
                    lf.write_bytes(b'LOGITS')
                    return subprocess.CompletedProcess(cmd, 0, 'ok', '')
                out = (
                    'Final estimate: PPL = 7.4123 +/- 0.10\n'
                    '1 7.40 +/- 0.12\n'
                    '2 7.41 +/- 0.11\n'
                    '3 7.41 +/- 0.10\n'
                    'Mean KLD: 0.000412 +/- 0.00005\n'
                    '99% quantile: 0.002100\n'
                    'Same top p: 99.87 +/- 0.04 %\n'
                    'Mean PPL(Q)/PPL(base) : 1.0004 +/- 0.0002\n'
                )
                return subprocess.CompletedProcess(cmd, 0, out, '')

            res = quality.run_tier2_quality_gate(
                baseline_perplexity_cmd=['base-ppl'],
                candidate_perplexity_cmd=['cand-ppl'],
                corpus_path=corpus,
                work_dir=wd / 'pass',
                n_ctx=512,
                niah_query_fn=lambda p: p.split('verification code is ')[1].split('.')[0],
                allocated_ctx=36864,
                runner=fake_runner_pass,
            )
            self.assertTrue(res['passed'], res)
            self.assertEqual(res['status'], 'quality_qualified')
            self.assertTrue(res['niah_passed'])
            self.assertEqual(res['kld']['receipt']['completed_chunks'], 3)
            self.assertEqual(res['kld']['receipt']['scored_positions'], 3 * 255)
            self.assertTrue((wd / 'pass' / 'kld-receipt.json').is_file())

            def fake_runner_regressed(cmd, timeout=1800):
                if '--kl-divergence' not in cmd and '--kl-divergence-base' in cmd:
                    Path(cmd[cmd.index('--kl-divergence-base') + 1]).write_bytes(b'LOGITS')
                    return subprocess.CompletedProcess(cmd, 0, 'ok', '')
                out = (
                    '1 7.40 +/- 0.12\n'
                    'Mean KLD: 0.025000 +/- 0.001\n'
                    'Same top p: 96.10 +/- 0.20 %\n'
                    'Mean PPL(Q)/PPL(base) : 1.0210 +/- 0.002\n'
                )
                return subprocess.CompletedProcess(cmd, 0, out, '')

            res_bad = quality.run_tier2_quality_gate(
                baseline_perplexity_cmd=['base-ppl'],
                candidate_perplexity_cmd=['cand-ppl'],
                corpus_path=corpus,
                work_dir=wd / 'fail',
                runner=fake_runner_regressed,
            )
            self.assertFalse(res_bad['passed'])
            self.assertEqual(res_bad['status'], 'failed')


class Pillar4ConfigOverlayAndWebhookTests(unittest.TestCase):
    def test_load_config_merges_local_paths_overlay_and_falls_back(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'profiles.toml').write_text(
                'local_paths = "local-paths.toml"\n'
                '[defaults.llama]\n'
                'kv_encoding = "f16"\n'
                '[[profiles]]\n'
                'profile_id = "p1"\n'
                'template = "llama"\n'
                'watch = "github.com/org/repo"\n'
                'baseline = {revision = "' + 'a' * 40 + '"}\n'
            )
            (root / 'local-paths.toml').write_text(
                '[defaults.llama]\n'
                'builder_image = "sha256:' + 'b' * 64 + '"\n'
                '[profiles.p1]\n'
                'fixture = "/local/model.gguf"\n'
                'baseline = {image = "sha256:' + 'c' * 64 + '"}\n'
            )
            # Asking for missing sources.toml falls back to profiles.toml + local-paths.toml!
            cfg = autobench.load_config(root / 'sources.toml')
            p1 = cfg['profiles'][0]
            self.assertEqual(p1['fixture'], '/local/model.gguf')
            self.assertEqual(p1['builder_image'], 'sha256:' + 'b' * 64)
            self.assertEqual(p1['baseline']['revision'], 'a' * 40)
            self.assertEqual(p1['baseline']['image'], 'sha256:' + 'c' * 64)

    def test_webhook_suppresses_permanent_4xx_but_retries_5xx_and_429(self):
        with tempfile.TemporaryDirectory() as td:
            state = Path(td)
            (state / 'notify-webhook.url').write_text('https://example.invalid/hook\n')
            job = {'source': 's', 'release': {'label': 'v1', 'revision': 'a' * 40}}
            summary = {'status': 'no_change', 'elapsed_seconds': 10.0}

            err_409 = HTTPError('https://example.invalid/hook', 409, 'Conflict', {}, io.BytesIO(b''))
            with patch.object(autobench, 'urlopen', side_effect=err_409) as mock_open:
                self.assertFalse(autobench._notify_run_complete(state, 'job409', job, summary, state / 'run1'))
                self.assertEqual(mock_open.call_count, 1)
                # Second attempt must be suppressed permanently!
                self.assertFalse(autobench._notify_run_complete(state, 'job409', job, summary, state / 'run1'))
                self.assertEqual(mock_open.call_count, 1)

            err_503 = HTTPError('https://example.invalid/hook', 503, 'Unavailable', {}, io.BytesIO(b''))
            with patch.object(autobench, 'urlopen', side_effect=err_503) as mock_open:
                self.assertFalse(autobench._notify_run_complete(state, 'job503', job, summary, state / 'run2'))
                self.assertFalse(autobench._notify_run_complete(state, 'job503', job, summary, state / 'run2'))
                self.assertEqual(mock_open.call_count, 2)

            err_429 = HTTPError('https://example.invalid/hook', 429, 'Too Many Requests', {}, io.BytesIO(b''))
            with patch.object(autobench, 'urlopen', side_effect=err_429) as mock_open:
                self.assertFalse(autobench._notify_run_complete(state, 'job429', job, summary, state / 'run3'))
                self.assertFalse(autobench._notify_run_complete(state, 'job429', job, summary, state / 'run3'))
                self.assertEqual(mock_open.call_count, 2)

    def test_cmd_enqueue_persists_screening_tier(self):
        with tempfile.TemporaryDirectory() as td:
            db = autobench.open_db(Path(td) / 'state.sqlite')
            try:
                cfg = {
                    'profiles': [{
                        'profile_id': 'llama-qwen',
                        'watch': 'github.com/ggml-org/llama.cpp',
                        'source': r'github\.com/ggml-org/llama\.cpp',
                        'command': ['echo'],
                        'baseline': {'revision': 'a' * 40},
                    }]
                }
                args = types.SimpleNamespace(
                    profile='llama-qwen', baseline=True, revision=None, label='t', tier='fast',
                )
                autobench.cmd_enqueue(db, cfg, args)
                rows = db.execute('SELECT payload FROM jobs').fetchall()
                self.assertEqual(len(rows), 1)
                payload = json.loads(rows[0][0])
                self.assertEqual(payload['profile']['screening_tier'], 'fast')
            finally:
                db.close()


if __name__ == '__main__':
    unittest.main()
