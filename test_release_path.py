import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import autobench
from harness.lease import LocalLease, recover_local
from harness.native_build import prepare_native
from harness.screen import evaluate_run, measure_screen, timing_samples
from test_cross_platform import FAKE_LLAMA_SERVER_CODE


class ReleasePathTests(unittest.TestCase):
    def test_shared_screen_and_calibration(self):
        with tempfile.TemporaryDirectory() as t, patch('harness.screen.ArmMonitor') as monitor:
            monitor.return_value.__enter__.return_value.report.return_value = {}
            state = Path(t)
            job = dict(source='test', release=dict(revision='a'),
                       profile=dict(baseline=dict(revision='a'), context_size=4096))
            def measure(arm, label):
                timing = dict(prompt_n=128, cache_n=0, predicted_n=16, prompt_per_second=100,
                              predicted_per_second=50 if arm=='baseline' or job['release']['revision']=='a' else 30)
                return dict(prefills={'128': {'samples': [dict(timings=timing)]}})
            result = measure_screen({}, measure)
            self.assertEqual(result['design']['order'], ['baseline','candidate','candidate','baseline'])
            evaluate_run(state, job, {}, result)
            self.assertEqual(result['verdict'], 'inconclusive')
            registry = (state / 'noise-registry.json').read_bytes()
            job['release']['revision'] = 'b'
            result = measure_screen({}, measure)
            evaluate_run(state, job, {}, result)
            self.assertEqual(result['verdict'], 'slower')
            result['contention']['invalid'] = True
            job['release']['revision'] = 'a'
            evaluate_run(state, job, {}, result)
            self.assertEqual(result['verdict'], 'invalid')
            self.assertEqual((state / 'noise-registry.json').read_bytes(), registry)

    def test_only_idle_guarded_gateway_is_allowed_after_admission(self):
        from harness.lease import detect_daily_driver
        idle = dict(status='ok', router=True, labflow_guarded=True, backend_running=False,
                    active_model=None, starting_model=None, in_flight=0)
        with patch('harness.lease.http.client.HTTPConnection') as client:
            response = client.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(idle).encode()
            def detected(admitted=True, ports=(8080,)):
                return detect_daily_driver(port_probe=ports.__contains__, labflow_admitted=admitted)['detected']
            self.assertFalse(detected())
            self.assertTrue(detected(False))
            self.assertTrue(detected(ports=(8080, 11434)))
            for change in [dict(backend_running=True), dict(starting_model='qwen'),
                           dict(in_flight=1), dict(labflow_guarded=False)]:
                response.read.return_value = json.dumps(idle | change).encode()
                self.assertTrue(detected())
            response.read.side_effect = TimeoutError()
            self.assertTrue(detected())

    def test_unmanaged_live_server_blocks_labflow_screen(self):
        with patch.dict(os.environ, AUTOBENCH_LEASE='labflow'), patch(
                'harness.lease.detect_daily_driver', return_value=dict(detected=True, identity='router')):
            with self.assertRaisesRegex(RuntimeError, 'still active'):
                measure_screen({}, None)

    def test_no_assumed_cache_or_prompt_counts(self):
        for timing in [{}, {'prompt_n': 100}, {'cache_n': 1, 'prompt_n': 100}]:
            with self.assertRaises(ValueError):
                list(timing_samples({}, 100, 1, dict(timings=timing)))

    def test_recovery_preserves_marker_on_canary_failure(self):
        with tempfile.TemporaryDirectory() as t:
            marker = Path(t) / 'autobench-recovery.json'
            marker.write_text(json.dumps(dict(container='test')))
            with patch('harness.lease._check_inference', side_effect=RuntimeError('canary failed')), \
                 patch('harness.lease.time.monotonic', side_effect=[0, 121]):
                with self.assertRaisesRegex(RuntimeError, 'canary failed'):
                    recover_local(t, runner=lambda *a, **kw: subprocess.CompletedProcess([], 0))
            self.assertTrue(marker.exists())

    def test_failure_leaves_report_and_preserves_previous_attempt(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            model = root / 'fixture.gguf'
            model.write_bytes(b'fixture')
            args = argparse.Namespace(model=model, output=root/'out', repo='fixture',
                                      old_ref='old', new_ref='new')
            with patch('autobench._execute_ab', side_effect=RuntimeError('bad build')):
                with self.assertRaisesRegex(RuntimeError, 'bad build'):
                    autobench.cmd_ab(args)
            report = args.output / 'REPORT.md'
            self.assertIn('bad build', report.read_text())
            with self.assertRaisesRegex(ValueError, 'empty output'):
                autobench.cmd_ab(args)
            self.assertIn('bad build', report.read_text())

    def test_prebuilt_identity(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / 'binary'
            path.write_bytes(b'build')
            with self.assertRaisesRegex(ValueError, 'both'):
                prepare_native(Path(t), '', ['a'*40, 'b'*40], [path, None], 'cuda')
            with patch('harness.native_build.subprocess.run', return_value=subprocess.CompletedProcess(
                    [], 0, 'version: 2000 (aaaaaaaa)', '')):
                with self.assertRaisesRegex(ValueError, 'reported'):
                    prepare_native(Path(t), '', ['a'*40, 'b'*40], [path, path], 'cuda')

    def test_missing_png_is_reported(self):
        with tempfile.TemporaryDirectory() as t, patch('benchmark_card.execute', side_effect=FileNotFoundError):
            out = Path(t)
            summary = dict(job=dict(source='test', profile=dict(baseline=dict(revision='a')),
                                    release=dict(revision='b', label='test')), status='failed')
            (out / 'summary.json').write_text('{}')
            links = autobench._report_cards(out, summary)
            self.assertTrue(summary['report_errors'])
            self.assertIn('benchmark-metrics.json', str(links))
            self.assertNotIn('(benchmark.png)', str(links))

    @unittest.skipUnless(os.name == 'posix' and shutil.which('cmake'), 'POSIX fixture with CMake')
    def test_default_command_builds_pinned_arms_and_reports(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            src = root / 'fixture'
            src.mkdir()
            def git(*args):
                return subprocess.check_output(['git', '-C', str(src), '-c', 'user.email=fixture@example.org',
                    '-c', 'user.name=Fixture', *args], text=True).strip()
            git('init', '-q')
            (src / 'CMakeLists.txt').write_text("""
cmake_minimum_required(VERSION 3.15)
project(fixture NONE)
execute_process(COMMAND git rev-parse HEAD WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                OUTPUT_VARIABLE REV OUTPUT_STRIP_TRAILING_WHITESPACE)
configure_file(server.in bin/llama-server @ONLY)
add_custom_target(llama-server ALL)
""")
            refs = []
            for tag in ('old', 'new'):
                path = src / 'server.in'
                path.write_text(FAKE_LLAMA_SERVER_CODE.replace('args = sys.argv[1:]',
                    "if '--version' in sys.argv: print('version: 1234 (@REV@)'); sys.exit()\nargs = sys.argv[1:]")
                    + '\n# ' + tag)
                path.chmod(0o755)
                git('add', '.')
                git('commit', '-qm', tag)
                git('tag', tag)
                refs.append(git('rev-parse', 'HEAD'))
            model = root / 'fixture.gguf'
            model.write_bytes(b'GGUF' + struct.pack('<IQQQ', 3, 1, 0, 17) + b'token_embd.weight' +
                              struct.pack('<IQIQ', 1, 1, 0, 0) + bytes(128))
            suite = root / 'fixture.toml'
            suite.write_text('prefill_lengths = [64, 128, 256, 512, 1024]\ncontext_decode_tokens = 16\nrepeats=2\n')
            args = argparse.Namespace(model=model, output=root/'out', backend='vulkan', repo=str(src),
                old_ref='old', new_ref='new', adapter=None, pause_server=False, use_labflow=False, gpu=None,
                context_size=131072, suite=str(suite), timeout=60, check_output=True)
            fixture_env = dict(platform_kind='linux-amd', gpu=dict(name='fixture', driver_version='1'),
                               kernel='fixture', cpu='fixture')
            with contextlib.redirect_stdout(io.StringIO()), patch('autobench._collect_environment', return_value=fixture_env):
                out, recipe = autobench.cmd_ab(args, state=root/'state',
                    lease_factory=lambda st, g, **kw: LocalLease(st, g, port_probe=lambda _:False))
            self.assertEqual([recipe['baseline_revision'], recipe['revision']], refs)
            for role in ('baseline', 'candidate'):
                self.assertEqual(len(recipe['subject'][role]['engine']['binary_sha256']), 64)
            self.assertEqual(recipe['design']['blocks'], 2)
            self.assertEqual(len(recipe['workload']['prompt_sha256']), 64)
            self.assertEqual(recipe['quality']['candidate']['passed'], 20)
            self.assertEqual(recipe['config']['sampling']['n_predict'], 16)
            self.assertIsNone(recipe['subject']['candidate']['model']['revision'])
            report = (out / 'REPORT.md').read_text()
            self.assertIn('cards/1/benchmark-metrics.json', report)
            if shutil.which('rsvg-convert'):
                self.assertIn('cards/1/benchmark.png', report)
            self.assertTrue((out / 'report.html').exists())
            from harness.tracker import read_attempt
            attempt = read_attempt(out, None, {})
            self.assertIsNone(attempt['issue'])
            self.assertEqual(attempt['quality'], 'passed')
