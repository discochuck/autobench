"""Tests for Phase 5: standalone LocalLease vs optional Labflow v1 lease protocol."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import autobench
from harness.lease import LocalLease, detect_labflow, query_labflow_recovery, recover_local


FAKE_ADAPTER_CODE = """
import json, os, sys
from pathlib import Path
assert os.environ.get('AUTOBENCH_LEASE') in ('local', 'labflow'), 'missing AUTOBENCH_LEASE'
out = Path(sys.argv[2])
samples = []
for b, (lb, lc) in enumerate([(1, 2), (3, 4)], 1):
    for rep in (1, 2, 3):
        samples.append({'arm': 'baseline', 'launch': lb, 'block': b, 'metric': 'prefill', 'unit': 'tok/s', 'length': 32768, 'rep': rep, 'value': 900.0 + rep, 'source': 'server', 'prompt_n': 32768, 'cache_n': 0, 'predicted_n': 128})
        samples.append({'arm': 'candidate', 'launch': lc, 'block': b, 'metric': 'prefill', 'unit': 'tok/s', 'length': 32768, 'rep': rep, 'value': 990.0 + rep, 'source': 'server', 'prompt_n': 32768, 'cache_n': 0, 'predicted_n': 128})
(out / 'result.json').write_text(json.dumps({
    'samples': samples,
    'metrics': {'32K prefill (tok/s)': {'baseline': 902.0, 'matched': 992.0}},
    'reason': 'Fake engine screen completed under lease=' + os.environ['AUTOBENCH_LEASE'],
}))
"""

FAKE_LABFLOW_SHIM = f"""#!{sys.executable}
import json, os, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
if args[:2] == ['version', '--json']:
    print(json.dumps({{'version': '0.2.0', 'protocol': 1}}))
    raise SystemExit(0)
if args[:2] == ['status', '--json']:
    print(json.dumps({{'protocol': 1, 'recovery_pending': False}}))
    raise SystemExit(0)
if args[:1] == ['run']:
    lease_path = None
    if '--lease-json' in args:
        lease_path = Path(args[args.index('--lease-json') + 1])
    sep = args.index('--')
    cmd = args[sep + 1:]
    env = dict(os.environ, LABFLOW_JOB='a' * 32)
    rc = subprocess.call(cmd, env=env)
    if lease_path:
        lease_path.write_text(json.dumps({{
            'version': '0.2.0', 'protocol': 1, 'queue_id': 'a' * 32, 'lease_id': 'a' * 32,
            'gpu_key': 'default', 'wait_s': 0.01,
            'paused_server': {{'kind': 'docker', 'container': 'fake-router', 'models_loaded': ['m1']}},
            'pause': {{'duration_s': 0.2, 'vram_freed_mib': 8000, 'vram_verified': True}},
            'restore': {{'duration_s': 0.3, 'health_ok': True, 'canary_ok': True, 'error': None}},
            'recovery_events': [],
        }}))
    raise SystemExit(rc)
raise SystemExit(2)
"""


class LeaseIntegrationTests(unittest.TestCase):
    def test_detect_labflow_fallback_on_missing_or_old_protocol(self):
        ok, reason = detect_labflow(which=lambda _: None)
        self.assertFalse(ok)
        self.assertIn('not found', reason)

        ok_old, reason_old = detect_labflow(
            which=lambda _: '/usr/bin/labflow',
            runner=lambda cmd, timeout=5.0: subprocess.CompletedProcess(cmd, 0, '{"protocol": 0}', ''),
        )
        self.assertFalse(ok_old)
        self.assertIn('protocol', reason_old)

        ok_good, info = detect_labflow(
            which=lambda _: '/usr/bin/labflow',
            runner=lambda cmd, timeout=5.0: subprocess.CompletedProcess(cmd, 0, '{"version":"0.2.0","protocol":1}', ''),
        )
        self.assertTrue(ok_good)
        self.assertEqual(info['protocol'], 1)

    @patch('harness.lease._check_inference')
    def test_local_lease_refuses_active_server_and_safely_pauses_and_recovers(self, canary):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state'
            # Port 8080 open -> refuses without --pause-server
            with self.assertRaisesRegex(RuntimeError, '--pause-server'):
                with LocalLease(state, port_probe=lambda p: p == 8080):
                    pass

            # Docker container active -> pause + recovery marker + restore
            calls: list[list[str]] = []

            def fake_docker(cmd, timeout=15.0):
                calls.append(cmd)
                if cmd[:2] == ['docker', 'inspect']:
                    return subprocess.CompletedProcess(cmd, 0, 'false' if any(c[1] == 'stop' for c in calls) else 'true', '')
                return subprocess.CompletedProcess(cmd, 0, '', '')

            with LocalLease(
                state,
                pause_server=True,
                router_container='my-router',
                runner=fake_docker,
                port_probe=lambda _: False,
            ) as lease:
                self.assertTrue((state / 'autobench-recovery.json').exists())
                self.assertEqual(lease.daily_driver['action'], 'paused')
            self.assertFalse((state / 'autobench-recovery.json').exists())
            self.assertIn(['docker', 'stop', '-t', '120', 'my-router'], calls)
            self.assertIn(['docker', 'start', 'my-router'], calls)

            # Simulated crash leaving marker -> blocks next LocalLease until recover_local
            (state / 'autobench-recovery.json').write_text(json.dumps({
                'container': 'my-router', 'start_cmd': ['docker', 'start', 'my-router'],
            }))
            with self.assertRaisesRegex(RuntimeError, 'autobench recover'):
                with LocalLease(state, port_probe=lambda _: False):
                    pass
            rec = recover_local(state, runner=fake_docker)
            self.assertTrue(rec['recovered'])
            self.assertEqual(canary.call_count, 2)
            self.assertFalse((state / 'autobench-recovery.json').exists())

    def test_e2e_standalone_without_labflow_and_with_fake_labflow_shim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / 'fake_adapter.py'
            adapter.write_text(FAKE_ADAPTER_CODE)

            # 1) Standalone: use_labflow=False and NO labflow on PATH
            st_local = root / 'state_local'
            st_local.mkdir()
            db1 = autobench.open_db(st_local / 'state.sqlite')
            self.addCleanup(db1.close)
            cfg1 = {
                'profiles': [{
                    'source': r'github\.com/team/engine',
                    'watch': 'github.com/team/engine',
                    'use_labflow': False,
                    'command': [sys.executable, str(adapter)],
                    'baseline': {'revision': 'a' * 40, 'model_sha256': 'm' * 64},
                }]
            }
            autobench.observe(db1, 'github.com/team/engine', [{'revision': 'b' * 40, 'label': 'v2.0.0'}], cfg1)
            with patch('autobench._collect_environment', return_value={'platform_kind': 'linux'}), \
                 patch('autobench.labflow_recovery_pending', return_value=False), \
                 patch('autobench._make_local_lease', lambda st, g, **kw: LocalLease(st, g, port_probe=lambda _: False)):
                autobench.run_job(db1, st_local)
            run_dir1 = next(st_local.glob('runs/*/*'))
            sum1 = json.loads((run_dir1 / 'summary.json').read_text())
            self.assertEqual(sum1['lease']['kind'], 'local')
            self.assertTrue((run_dir1 / 'REPORT.md').is_file())
            self.assertTrue((run_dir1 / 'benchmark-metrics.json').is_file())

            # 2) With fake labflow shim on PATH
            shim_dir = root / 'bin'
            shim_dir.mkdir()
            shim = shim_dir / ('labflow.py' if sys.platform == 'win32' else 'labflow')
            shim.write_text(FAKE_LABFLOW_SHIM)
            shim.chmod(0o755)
            if sys.platform == 'win32':
                (shim_dir / 'labflow.cmd').write_text(f'@"{sys.executable}" "{shim}" %*\r\n')
            st_lf = root / 'state_lf'
            st_lf.mkdir()
            db2 = autobench.open_db(st_lf / 'state.sqlite')
            self.addCleanup(db2.close)
            cfg2 = {
                'profiles': [{
                    'source': r'github\.com/team/engine',
                    'watch': 'github.com/team/engine',
                    'use_labflow': 'auto',
                    'command': [sys.executable, str(adapter)],
                    'baseline': {'revision': 'a' * 40, 'model_sha256': 'm' * 64},
                }]
            }
            autobench.observe(db2, 'github.com/team/engine', [{'revision': 'b' * 40, 'label': 'v2.0.0'}], cfg2)
            with patch.dict(os.environ, {'PATH': f'{shim_dir}{os.pathsep}{os.environ.get("PATH", "")}'}), \
                 patch('autobench._collect_environment', return_value={'platform_kind': 'linux'}):
                autobench.run_job(db2, st_lf)
            run_dir2 = next(st_lf.glob('runs/*/*'))
            sum2 = json.loads((run_dir2 / 'summary.json').read_text())
            self.assertEqual(sum2['lease']['kind'], 'labflow')
            self.assertEqual(sum2['lease']['labflow']['paused_server']['container'], 'fake-router')
            self.assertTrue(sum2['lease']['labflow']['restore']['canary_ok'])
            self.assertTrue((run_dir2 / 'REPORT.md').is_file())


if __name__ == '__main__':
    unittest.main()
