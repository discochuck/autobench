"""Tests for Phase 8: auto-bisect on confirmed regressions and standalone `autobench ab`."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import autobench
from autobench_stats import NoiseRegistry
from harness.lease import LocalLease


class BisectTests(unittest.TestCase):
    def test_bisect_reuses_skipped_releases_then_commits_and_respects_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = autobench.open_db(Path(tmp) / 'state.sqlite')
            self.addCleanup(db.close)
            src = 'github.com/ggml-org/llama.cpp'
            base_profile = {
                'source': src,
                'command': ['run'],
                'baseline': {'revision': '0' * 40},
                'latest_only': True,
            }
            # Observe v1, v2, v3, v4 -> v1..v3 become 'skipped', v4 is 'queued'
            for i in (1, 2, 3, 4):
                autobench.observe(db, src, [{'revision': str(i) * 40, 'label': f'v1.{i}.0'}],
                                  {'latest_only': True, 'profiles': [base_profile]})

            v4_row = db.execute("SELECT payload FROM jobs WHERE state='queued'").fetchone()
            v4_job = json.loads(v4_row[0])

            # Confirm v4 regressed -> midpoint of [v1, v2, v3] is v2!
            mid_id = autobench.plan_bisect_step(db, v4_job, 'slower', max_steps=8)
            self.assertIsNotNone(mid_id)
            mid_payload, mid_state = db.execute('SELECT payload, state FROM jobs WHERE id=?', (mid_id,)).fetchone()
            mid_job = json.loads(mid_payload)
            self.assertEqual(mid_state, 'queued')
            self.assertEqual(mid_job['release']['label'], 'v1.2.0')
            self.assertEqual(mid_job['profile']['bisect']['step'], 1)
            self.assertEqual(mid_job['profile']['bisect']['via'], 'skipped_release')

            # Clear remaining skipped releases and test commit-level fallback
            with db:
                db.execute("UPDATE jobs SET state='completed' WHERE state='skipped'")
            commits = [f'{c:040x}' for c in range(10, 15)]
            c_id = autobench.plan_bisect_step(
                db, mid_job, 'slower', max_steps=8,
                commit_lister=lambda _s, _g, _b: commits,
            )
            self.assertIsNotNone(c_id)
            c_job = json.loads(db.execute('SELECT payload FROM jobs WHERE id=?', (c_id,)).fetchone()[0])
            self.assertEqual(c_job['release']['revision'], commits[2])
            self.assertEqual(c_job['profile']['bisect']['via'], 'commit')
            self.assertEqual(c_job['profile']['bisect']['step'], 2)

            # Respect max_steps cap
            capped_job = json.loads(json.dumps(c_job))
            capped_job['profile']['bisect']['step'] = 8
            self.assertIsNone(
                autobench.plan_bisect_step(
                    db, capped_job, 'slower', max_steps=8,
                    commit_lister=lambda _s, _g, _b: commits,
                )
            )


class StandaloneABTests(unittest.TestCase):
    def test_autobench_ab_runs_standalone_without_config_or_labflow_and_prints_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / 'state'
            state.mkdir()
            out = root / 'ab-out'
            model = root / 'demo.gguf'
            model.write_bytes(b'GGUF' + b'\x00' * 1024)

            # Seed noise registry so verdict evaluates cleanly to 'slower'
            env_stub = {'platform_kind': 'linux-nvidia', 'os': 'Linux', 'os_build': 'Ubuntu', 'kernel': '6.8',
                        'gpu': {'name': 'RTX 4090', 'driver_version': '550.0', 'is_display': False}}
            fp_hash = NoiseRegistry.fingerprint_hash({
                'platform_kind': 'linux-nvidia', 'os_build': 'Ubuntu',
                'driver_version': '550.0', 'gpu_name': 'RTX 4090', 'kernel': '6.8',
            })
            model_sha = autobench._cached_file_sha256(state, model)
            reg = NoiseRegistry(state / 'noise-registry.json')
            reg.entries[NoiseRegistry.make_key(fp_hash, 'github.com/ggml-org/llama.cpp', model_sha, 'prefill', 32768)] = {
                'sigma_launch': 0.01, 'n_aa_runs': 5, 'fingerprint_details': {'driver_version': '550.0'},
            }
            reg.save()

            adapter = root / 'fake_ab_adapter.py'
            adapter.write_text(
                'import json, os, sys; from pathlib import Path\n'
                'assert os.environ.get("AUTOBENCH_LEASE") == "local"\n'
                'job = json.loads(Path(sys.argv[1]).read_text())\n'
                'assert job["profile"]["backend"] == "cuda"\n'
                'out = Path(sys.argv[2])\n'
                'samples = []\n'
                'for b, (lb, lc) in enumerate([(1,2),(3,4)], 1):\n'
                '  for r in (1,2,3):\n'
                '    samples.append({"arm":"baseline","launch":lb,"block":b,"metric":"prefill","unit":"tok/s","length":32768,"rep":r,"value":1000.0,"source":"server","prompt_n":32768,"cache_n":0,"predicted_n":128})\n'
                '    samples.append({"arm":"candidate","launch":lc,"block":b,"metric":"prefill","unit":"tok/s","length":32768,"rep":r,"value":920.0,"source":"server","prompt_n":32768,"cache_n":0,"predicted_n":128})\n'
                '(out / "result.json").write_text(json.dumps({"samples": samples, "metrics": {"32K prefill (tok/s)": {"baseline": 1000.0, "matched": 920.0}}}))\n'
            )

            ns = argparse.Namespace(
                old_ref='a' * 40,
                new_ref='b' * 40,
                model=str(model),
                suite='speed-128k',
                repo='github.com/ggml-org/llama.cpp',
                backend='auto',
                context_size=None,
                gpu=None,
                output=str(out),
                timeout=60,
                pause_server=False,
                use_labflow=False,
                adapter=[sys.executable, str(adapter)],
            )
            buf = io.StringIO()
            with patch('autobench.detect_platform', return_value='linux-nvidia'), \
                 patch('autobench._collect_environment', return_value=env_stub), \
                 contextlib.redirect_stdout(buf):
                run_dir, recipe = autobench.cmd_ab(
                    ns,
                    state=state,
                    lease_factory=lambda st, g, **kw: LocalLease(st, g, port_probe=lambda _: False),
                )
            self.assertEqual(run_dir, out.resolve())
            self.assertEqual(recipe['verdict']['overall'], 'slower')
            self.assertIn('SLOWER', buf.getvalue())
            for name in ('recipe.json', 'VERDICT.md', 'verdict.svg', 'report.html', 'benchmark.svg', 'benchmark-metrics.json'):
                self.assertTrue((out / name).is_file(), f'missing {name}')


if __name__ == '__main__':
    unittest.main()
