import contextlib
import io
import os
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import autobench
from adapters.benchmark_workloads import (
    Checkpoints, judge_audio_screen, judge_gguf_screen, percentile, word_error_rate,
)
from wiki import build as wiki_build


class QueueTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        self.enterContext(patch.dict(os.environ, {'LABFLOW_STATE': str(self.state / 'labflow')}))
        self.enterContext(patch('autobench._collect_environment', return_value={'platform_kind': 'test'}))
        self.enterContext(patch('autobench.detect_labflow', return_value=(True, {'version': '0.2.0', 'protocol': 1})))
        self.enterContext(patch('autobench.query_labflow_recovery', return_value=False))
        self.db = autobench.open_db(self.state / 'state.sqlite')
        self.addCleanup(self.db.close)
        self.key = 'huggingface.co/team/model'
        self.config = {'profiles': [{'source': self.key, 'baseline': {'revision': 'a' * 40},
                                     'command': ['local-runner']}]}

    def release(self, revision, checksum):
        return {'revision': revision * 40, 'label': revision,
                'files': [{'name': 'weights.gguf', 'hash': checksum, 'size': 3}]}

    def test_duplicate_polls_and_docs_only_changes(self):
        autobench.observe(self.db, self.key, [self.release('b', '123')], self.config)
        with contextlib.closing(sqlite3.connect(self.state / 'state.sqlite')) as restarted:
            autobench.observe(restarted, self.key, [self.release('c', '123')], self.config)
            self.assertEqual(restarted.execute('SELECT count(*) FROM jobs').fetchone()[0], 1)
            autobench.observe(restarted, self.key, [self.release('d', '456')], self.config)
            self.assertEqual(restarted.execute('SELECT count(*) FROM jobs').fetchone()[0], 2)

    def test_explicit_pending_source_is_watched_without_queueing(self):
        profile = {'source': self.key, 'watch': self.key, 'branch': '3.00bpw'}
        with patch('autobench.candidates', return_value=[self.release('b', '123')]) as fetch:
            errors = autobench.poll(self.db, {'profiles': [profile]}, {'sources': {}})
        self.assertEqual(errors, {})
        self.assertEqual(fetch.call_args.args[0]['branch'], '3.00bpw')
        self.assertEqual(self.db.execute('SELECT count(*) FROM releases').fetchone()[0], 1)
        self.assertEqual(self.db.execute('SELECT count(*) FROM jobs').fetchone()[0], 0)

    def test_unchanged_selected_weight_does_not_queue(self):
        profile = self.config['profiles'][0]
        profile['baseline']['sha256'] = '123'
        profile['model_file'] = r'weights\.gguf'
        release = self.release('b', '123')
        release['files'].append({'name': 'other.gguf', 'hash': '456', 'size': 3})
        autobench.observe(self.db, self.key, [release], self.config)
        self.assertEqual(self.db.execute('SELECT count(*) FROM jobs').fetchone()[0], 0)

    def test_stable_git_channel_peels_tag_and_skips_prerelease(self):
        refs = ('a' * 40 + '\trefs/tags/v2.0.0-rc1\n'
                + 'b' * 40 + '\trefs/tags/v1.2.0^{}\n'
                + 'c' * 40 + '\trefs/tags/v1.2.0\n')
        source = {'host': 'github.com', 'repo': 'team/engine', 'channel': 'stable_git_tag'}
        with patch('autobench.subprocess.check_output', return_value=refs):
            release, = autobench.candidates(source)
        self.assertEqual(release['label'], 'v1.2.0')
        self.assertEqual(release['revision'], 'b' * 40)
        # Non-empty tag list with zero matches raises a poll error naming the pattern
        only_builds = 'd' * 40 + '\trefs/tags/b7312\n'
        with patch('autobench.subprocess.check_output', return_value=only_builds):
            with self.assertRaisesRegex(ValueError, r'matched tag_pattern'):
                list(autobench.candidates(source))
        # Opt-in builds pattern matches bNNNN tags
        build_source = {**source, 'tag_pattern': r'b\d+'}
        with patch('autobench.subprocess.check_output', return_value=only_builds):
            rel_b, = autobench.candidates(build_source)
        self.assertEqual(rel_b['label'], 'b7312')
        self.assertTrue(autobench._semver_matches_track('b7312', 'builds'))

    def test_worker_defers_during_recovery_and_resumes_after(self):
        autobench.observe(self.db, self.key, [self.release('b', '123')], self.config)
        with patch('autobench.labflow_recovery_pending', return_value=True), \
             patch('autobench._run_managed') as dispatch, \
             patch('autobench.subprocess.run') as adapter:
            autobench.run_job(self.db, self.state)
            dispatch.assert_not_called()
            adapter.assert_called_once_with(
                ['labflow', 'recover', '--auto', '--max-attempts', '1', '--gpu', 'default',
                 '--project-root', str((self.state / 'runs').resolve())], check=True, timeout=300)
        self.assertEqual(self.db.execute('SELECT state FROM jobs').fetchone()[0], 'deferred')
        with patch('autobench.labflow_recovery_pending', return_value=False), \
             patch('autobench._run_managed', side_effect=FileNotFoundError('runner missing')) as adapter:
            autobench.run_job(self.db, self.state)
            adapter.assert_called_once()
        self.assertEqual(self.db.execute('SELECT state FROM jobs').fetchone()[0], 'failed')

    def test_leaderboard_extracts_k_suffix_labels(self):
        import leaderboard
        run_dir = self.state / 'lb-run'
        run_dir.mkdir()
        (run_dir / 'benchmark-metrics.json').write_text(json.dumps({
            'sections': [
                {'title': 'Decode', 'rows': [
                    {'label': 'Decode (tok/s)', 'values': [97.6, 97.9]},
                    {'label': '4K decode (tok/s)', 'values': [93.3, 93.2]},
                ]},
                {'title': 'Prefill', 'rows': [
                    {'label': '4K prefill (tok/s)', 'values': [4071.9, 4057.0]},
                    {'label': '127K prefill (tok/s)', 'values': [2501.8, 2497.2]},
                ]},
            ]
        }))
        metrics = leaderboard._extract_metrics(run_dir)
        self.assertEqual(metrics['short_decode'], 97.9)
        self.assertEqual(metrics['decode_4k'], 93.2)
        self.assertEqual(metrics['prefill_4k'], 4057.0)
        self.assertEqual(metrics['prefill_128k'], 2497.2)

    def test_worker_receipt_and_report(self):
        autobench.observe(self.db, self.key, [self.release('b', '123')], self.config)

        def adapter(argv, **kwargs):
            self.assertEqual(argv[:2], ['labflow', 'run'])
            result = {'verdict': 'improved', 'metrics': {'decode': {'baseline': 20, 'tuned': 23}}}
            (Path(argv[-1]) / 'result.json').write_text(json.dumps(result))

        with patch('autobench._run_managed', side_effect=adapter):
            autobench.run_job(self.db, self.state)
            autobench.run_job(self.db, self.state)
        report, = self.state.glob('runs/*/*/REPORT.md')
        self.assertIn('| decode | 20 | — | 23 |', report.read_text())
        self.assertIn('<svg', (report.parent / 'benchmark.svg').read_text())
        if autobench.shutil.which('rsvg-convert'):
            self.assertTrue((report.parent / 'benchmark.png').read_bytes().startswith(b'\x89PNG'))
        card = json.loads((report.parent / 'benchmark-metrics.json').read_text())
        self.assertEqual(card['sections'][0]['rows'][0]['values'], [20, 23])
        self.assertEqual(self.db.execute('SELECT state FROM jobs').fetchone()[0], 'improved')

    def test_pinned_repeat_prepares_its_model_without_release_file_metadata(self):
        profile = dict(self.config['profiles'][0], model_file=r'weights\.gguf', prepare=['prepare'])
        profile['baseline'] = {'revision': 'a' * 40, 'sha256': 'a' * 64}
        for revision, metadata, expected in (
            ('a', {}, 'inconclusive'),
            ('b', {}, 'failed'),
            ('a', {'files': []}, 'failed'),
        ):
            with self.subTest(revision=revision, metadata=metadata):
                release = {'revision': revision * 40, 'label': 'Repeat', **metadata}
                job = {'source': self.key, 'release': release, 'profile': profile}
                with self.db:
                    self.db.execute('INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?)',
                                    ('repeat', json.dumps(job), 'queued', 0))
                with patch('autobench._run_managed') as adapter:
                    def run(argv, **kwargs):
                        if argv[0] == 'labflow':
                            autobench.write(Path(argv[-1]) / 'result.json', {'verdict': expected})
                    adapter.side_effect = run
                    autobench.run_job(self.db, self.state)
                calls = [call.args[0][0] for call in adapter.call_args_list]
                self.assertEqual(calls, ['prepare', 'labflow'] if expected == 'inconclusive' else [])
                self.assertEqual(self.db.execute('SELECT state FROM jobs').fetchone()[0], expected)

    def test_failed_adapter_produces_report(self):
        autobench.observe(self.db, self.key, [self.release('b', '123')], self.config)
        with patch('autobench._run_managed', side_effect=FileNotFoundError('missing adapter')):
            autobench.run_job(self.db, self.state)
        report, = self.state.glob('runs/*/*/REPORT.md')
        self.assertIn('missing adapter', report.read_text())
        self.assertEqual(self.db.execute('SELECT state FROM jobs').fetchone()[0], 'failed')


class WorkloadTests(unittest.TestCase):
    def test_resume_requires_matching_contract_and_incomplete_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left, retry, changed, fresh_bracket = [root / name for name in ('1', '2', '3', '4')]
            for parent in (left, retry, changed, fresh_bracket):
                parent.mkdir()
            Checkpoints(left, 'pin-a', False, autobench.write).complete('decode', lambda: 42)
            resumed = Checkpoints(retry, 'pin-a', True, autobench.write)
            self.assertEqual(resumed.complete('decode', lambda: 99), 42)
            self.assertEqual(resumed.reused, ['decode'])
            changed_run = Checkpoints(changed, 'pin-b', True, autobench.write)
            self.assertEqual(changed_run.complete('decode', lambda: 99), 99)
            fresh = Checkpoints(fresh_bracket, 'pin-a', False, autobench.write)
            self.assertEqual(fresh.complete('decode', lambda: 123), 123)

    def test_word_errors_and_latency_percentiles(self):
        self.assertEqual(word_error_rate("Don't stop.", "DON’T stop"), 0)
        self.assertEqual(word_error_rate('one two three four', 'one extra three'), .5)
        self.assertEqual(percentile([4, 1, 2, 3], .5), 2.5)
        self.assertIsNone(percentile([], .95))

    def _gguf_row(self, decode, ttft, p4k, p8k, headroom=True):
        return {
            'c1_decode': decode,
            'ttft_short_s': ttft,
            'prefills': {
                '4096': {'timings': {'prompt_per_second': p4k}},
                '8192': {'timings': {'prompt_per_second': p8k}},
            },
            'memory': {'full_benchmark_headroom_passed': headroom},
        }

    def test_judge_gguf_screen_verdicts(self):
        before = self._gguf_row(50.0, 0.40, 1000.0, 900.0)
        after = self._gguf_row(51.0, 0.42, 1020.0, 910.0)
        ok_quality = {'baseline': {'passed': 2, 'scored': 2, 'retrieval': [{'passed': True}]},
                      'candidate': {'passed': 2, 'scored': 2, 'retrieval': [{'passed': True}]}}

        verdict, reason, _ = judge_gguf_screen(
            before, self._gguf_row(55.0, 0.40, 1010.0, 905.0), after, (4096, 8192), quality=ok_quality)
        self.assertEqual(verdict, 'improved')
        self.assertIn('decode', reason)

        verdict, reason, _ = judge_gguf_screen(
            before, self._gguf_row(47.0, 0.40, 1010.0, 905.0), after, (4096, 8192), quality=ok_quality)
        self.assertEqual(verdict, 'regressed')
        self.assertIn('decode', reason)

        bad_cand = {'baseline': ok_quality['baseline'],
                    'candidate': {'passed': 1, 'scored': 2, 'retrieval': [{'passed': True}]}}
        verdict, reason, _ = judge_gguf_screen(
            before, self._gguf_row(60.0, 0.30, 1200.0, 1100.0), after, (4096, 8192), quality=bad_cand)
        self.assertEqual(verdict, 'regressed')
        self.assertIn('quality gate', reason)

        verdict, _, _ = judge_gguf_screen(
            before, self._gguf_row(50.5, 0.41, 1010.0, 905.0), after, (4096, 8192), quality=ok_quality)
        self.assertEqual(verdict, 'inconclusive')

        verdict, _, _ = judge_gguf_screen(
            before, self._gguf_row(60.0, 0.30, 1200.0, 1100.0), after, (4096, 8192), same_build=True)
        self.assertEqual(verdict, 'inconclusive')

        verdict, reason, _ = judge_gguf_screen(
            before, self._gguf_row(50.5, 0.41, 1010.0, 905.0, headroom=False), after, (4096, 8192))
        self.assertEqual(verdict, 'regressed')
        self.assertIn('headroom', reason)

    def test_judge_audio_screen_verdicts(self):
        b = [{'rtf': 0.50, 'first_audio_seconds': 0.80}]
        a = [{'rtf': 0.52, 'first_audio_seconds': 0.82}]
        v, _, _ = judge_audio_screen(b, [{'rtf': 0.44, 'first_audio_seconds': 0.79}], a,
                                     audio_task='synthesis', before_wer=0.05, candidate_wer=0.05, after_wer=0.05)
        self.assertEqual(v, 'improved')
        v, reason, _ = judge_audio_screen(b, [{'rtf': 0.44, 'first_audio_seconds': 0.79}], a,
                                          audio_task='synthesis', before_wer=0.05, candidate_wer=0.10, after_wer=0.05)
        self.assertEqual(v, 'regressed')
        self.assertIn('WER', reason)
        v, _, _ = judge_audio_screen(b, [{'rtf': 0.51, 'first_audio_seconds': 0.81}], a,
                                     same_revision=True, audio_task='synthesis')
        self.assertEqual(v, 'inconclusive')


class PollingAndCLITests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        self.db = autobench.open_db(self.state / 'state.sqlite')
        self.addCleanup(self.db.close)

    def test_discover_skips_documents_by_default_and_filters_api_urls(self):
        root = self.state / 'scan'
        root.mkdir()
        (root / 'notes.md').write_text(
            'https://huggingface.co/api/models https://github.com/team/real-repo\n'
        )
        cfg = {'roots': [str(root)], 'hf_cache': str(self.state / 'hf-empty')}
        self.assertEqual(autobench.discover(cfg)['sources'], {})
        cfg['scan_documents'] = True
        found = autobench.discover(cfg)['sources']
        self.assertIn('github.com/team/real-repo', found)
        self.assertNotIn('huggingface.co/api/models', found)

    def test_poll_skips_pending_and_unprofiled_when_disabled(self):
        runnable = {'source': r'huggingface\.co/team/active', 'watch': 'huggingface.co/team/active',
                    'baseline': {'revision': 'a' * 40}, 'command': ['runner']}
        pending = {'source': r'github\.com/team/pending', 'watch': 'github.com/team/pending'}
        inv = {'sources': {'github.com/other/local': {'host': 'github.com', 'repo': 'other/local',
                                                      'evidence': [{'revision': 'a' * 40}]}}}
        config = {'poll_pending': False, 'poll_unprofiled': False, 'profiles': [runnable, pending]}
        polled = []
        with patch('autobench.candidates', side_effect=lambda src, known=None: polled.append(src['repo']) or []):
            errors = autobench.poll(self.db, config, inv)
        self.assertEqual(errors, {})
        self.assertEqual(polled, ['team/active'])

    def test_cli_status_show_cancel_retry_enqueue(self):
        key = 'huggingface.co/team/model'
        profile = {'source': key, 'watch': key, 'workload': 'Test screen',
                   'baseline': {'revision': 'a' * 40}, 'command': ['runner']}
        rel = {'revision': 'b' * 40, 'label': 'v2', 'url': 'https://example.invalid/v2',
               'files': [{'name': 'w.gguf', 'hash': '123', 'size': 10}]}
        autobench.observe(self.db, key, [rel], {'profiles': [profile]})
        job_id = self.db.execute('SELECT id FROM jobs').fetchone()[0]

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            autobench.cmd_status(self.db, self.state,
                                 type('A', (), {'state': None, 'source': None, 'limit': 30, 'all': False})())
        self.assertIn(job_id[:8], buf.getvalue())
        self.assertIn('team/model', buf.getvalue())

        with contextlib.redirect_stdout(io.StringIO()):
            autobench.cmd_cancel(self.db, type('A', (), {'jobs': [job_id[:8]], 'source': None, 'state': 'queued'})())
        self.assertEqual(self.db.execute('SELECT state FROM jobs WHERE id=?', (job_id,)).fetchone()[0], 'cancelled')

        with contextlib.redirect_stdout(io.StringIO()):
            autobench.cmd_retry(self.db, type('A', (), {'jobs': [job_id[:8]], 'failed': False, 'source': None})())
        self.assertEqual(self.db.execute('SELECT state FROM jobs WHERE id=?', (job_id,)).fetchone()[0], 'queued')

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            autobench.cmd_show(self.db, self.state, type('A', (), {'job': job_id[:8]})())
        self.assertIn('Test screen', buf.getvalue())

        with contextlib.redirect_stdout(io.StringIO()):
            autobench.cmd_enqueue(self.db, {'profiles': [profile]},
                                  type('A', (), {'profile': 'team/model', 'revision': 'c' * 40, 'label': 'manual'})())
        self.assertEqual(self.db.execute('SELECT count(*) FROM jobs').fetchone()[0], 2)


class WikiBuildTests(unittest.TestCase):
    def test_incremental_markdown_caching(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'README.md').write_text('# Methodology\n')
            camp = root / 'sample-bench'
            camp.mkdir()
            (camp / 'REPORT.md').write_text('# Report\n')
            out = root / '.autobench/wiki'
            with (patch.object(wiki_build, 'ROOT', root),
                  patch.object(wiki_build, 'OUTPUT', out),
                  patch.object(wiki_build, 'MODEL_LAB', root / 'missing-lab'),
                  patch.object(wiki_build, 'ARCHIVE', root / 'missing-archive'),
                  patch.object(wiki_build, 'render_markdown', side_effect=lambda *a: '<p>ok</p>') as render):
                with contextlib.redirect_stdout(io.StringIO()):
                    wiki_build.build()
                self.assertEqual(render.call_count, 2)
                render.reset_mock()
                with contextlib.redirect_stdout(io.StringIO()):
                    wiki_build.build()
                self.assertEqual(render.call_count, 0)
                (camp / 'REPORT.md').write_text('# Report updated!\n')
                with contextlib.redirect_stdout(io.StringIO()):
                    wiki_build.build()
                self.assertEqual(render.call_count, 1)


class TemplatesStagingAndGCTests(unittest.TestCase):
    def test_load_config_expands_templates_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / 'adapters' / 'runner.py'
            adapter.parent.mkdir()
            adapter.write_text('# runner\n')
            cfg_path = root / 'sources.toml'
            cfg_path.write_text(
                '[defaults.gguf]\n'
                'image = "sha256:abc"\n'
                'gpu_layers = 99\n'
                'command = ["/usr/bin/python3", "adapters/runner.py", "run"]\n\n'
                '[[profiles]]\n'
                'template = "gguf"\n'
                'watch = "huggingface.co/team/demo.model"\n'
                'gpu_layers = 24\n'
                'baseline = {revision = "' + 'a' * 40 + '"}\n'
            )
            cfg = autobench.load_config(cfg_path)
            p = cfg['profiles'][0]
            self.assertEqual(p['image'], 'sha256:abc')
            self.assertEqual(p['gpu_layers'], 24)
            self.assertEqual(p['source'], r'huggingface\.co/team/demo\.model')
            self.assertEqual(p['command'][1], str(adapter.resolve()))
            self.assertEqual(autobench.validate_config(cfg), [])

    def test_latest_only_cancels_superseded_queued_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            db = autobench.open_db(Path(directory) / 'state.sqlite')
            self.addCleanup(db.close)
            key = 'github.com/team/engine'
            cfg = {
                'latest_only': True,
                'profiles': [{'source': key, 'baseline': {'revision': 'a' * 40}, 'command': ['run']}],
            }
            autobench.observe(db, key, [{'revision': 'b' * 40, 'label': 'v1'}], cfg)
            autobench.observe(db, key, [{'revision': 'c' * 40, 'label': 'v2'}], cfg)
            states = dict(db.execute('SELECT json_extract(payload, "$.release.label"), state FROM jobs').fetchall())
            self.assertEqual(states, {'v1': 'skipped', 'v2': 'queued'})

    def test_stage_model_reuses_local_weight_and_resumes_range_download(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'state'
            state.mkdir()
            local_dir = Path(directory) / 'models'
            local_dir.mkdir()
            data = b'GGUF' + b'0123456789' * 10
            sha = hashlib.sha256(data).hexdigest()
            local_file = local_dir / 'existing.gguf'
            local_file.write_bytes(data)
            job = {
                'source': 'huggingface.co/team/repo',
                'release': {'revision': 'b' * 40, 'files': [{'name': 'm.gguf', 'hash': sha, 'size': len(data)}]},
                'profile': {'model_file': r'm\.gguf', 'max_model_bytes': 10**9,
                            'baseline': {'revision': 'a' * 40},
                            'artifact_search_dirs': [str(local_dir)]},
            }
            staged = Path(autobench.stage_model(state, job))
            self.assertTrue(staged.is_symlink())
            self.assertEqual(staged.resolve(), local_file.resolve())

            # Now test Range resume when no local file exists
            staged.unlink()
            local_file.unlink()
            part = state / 'artifacts' / f'{sha}.part'
            part.write_bytes(data[:20])

            class FakeResp(io.BytesIO):
                status = 206
                def __enter__(self): return self
                def __exit__(self, *a): return False

            seen_headers = {}
            class FakeOpener:
                def open(self, req, timeout=60):
                    seen_headers.update(dict(req.header_items()))
                    return FakeResp(data[20:])

            with patch('autobench.build_opener', return_value=FakeOpener()):
                resumed = Path(autobench.stage_model(state, job))
            self.assertEqual(seen_headers.get('Range'), 'bytes=20-')
            self.assertEqual(resumed.read_bytes(), data)
            self.assertFalse(part.exists())

    def test_cleanup_run_scratch_and_artifact_gc(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            db = autobench.open_db(state / 'state.sqlite')
            self.addCleanup(db.close)
            run = state / 'runs' / 'job1' / '100'
            run.mkdir(parents=True)
            (run / 'summary.json').write_text('{}')
            (run / 'REPORT.md').write_text('# ok\n')
            (run / 'llama-source').mkdir()
            (run / 'llama-source' / 'source.tar').write_bytes(b'x' * 1024)
            (run / 'candidate-runtime').mkdir()
            (run / 'candidate-runtime' / 'bin').write_bytes(b'y' * 2048)
            (run / 'llama-prism-b1-abcdef0-bin.tar.gz').write_bytes(b'z' * 512)

            cache = state / 'artifacts'
            cache.mkdir()
            pinned = cache / ('a' * 64 + '.gguf')
            old = cache / ('b' * 64 + '.gguf')
            pinned.write_bytes(b'p' * 5000)
            old.write_bytes(b'o' * 5000)
            os.utime(old, (1, 1))
            cfg = {'profiles': [{'source': 'x', 'baseline': {'revision': 'a' * 40, 'sha256': 'a' * 64}}]}
            args = type('A', (), {'prune_runs': True, 'max_artifact_gb': 0.000006,
                                  'include_pinned': False, 'dry_run': False})()
            with contextlib.redirect_stdout(io.StringIO()):
                autobench.cmd_gc(db, state, cfg, args)
            self.assertTrue((run / 'REPORT.md').is_file())
            self.assertFalse((run / 'llama-source').exists())
            self.assertFalse((run / 'candidate-runtime').exists())
            self.assertFalse((run / 'llama-prism-b1-abcdef0-bin.tar.gz').exists())
            self.assertTrue(pinned.exists())
            self.assertFalse(old.exists())

    def test_vendored_rocm_harness_imports_cleanly(self):
        import harness.rocm_gguf as rocm_gguf
        self.assertTrue(callable(rocm_gguf.configure))

    def test_engine_profiles_use_128k_context_and_verdict_label(self):
        cfg = autobench.load_config(Path(__file__).with_name('sources.example.toml'))
        self.assertEqual(autobench.validate_config(cfg), [])
        self.assertTrue(any(p.get('command') for p in cfg['profiles']))

        row = lambda d, p, cd: {
            'c1_decode': d, 'ttft_short_s': 0.4,
            'prefills': {'4096': {'timings': {'prompt_per_second': p, 'predicted_per_second': cd}}},
            'memory': {'full_benchmark_headroom_passed': True},
        }
        verdict, reason, _ = judge_gguf_screen(
            row(50, 1000, 40), row(50, 1010, 44), row(50, 1000, 40), (4096,), context_size=131072,
        )
        self.assertEqual(verdict, 'improved')
        self.assertIn('128K GGUF screen', reason)
        self.assertIn('4K decode', reason)

        from benchmark_card import gguf_tables
        arm = {
            'label': 'control', 'ok': True, 'samples': [], 'short_samples': [],
            'prefills': {'4096': {'samples': [{'ttft_s': 1.2, 'timings': {
                'prompt_n': 4096, 'cache_n': 0, 'prompt_per_second': 1000.0,
                'predicted_n': 64, 'predicted_per_second': 42.5,
            }}]}},
        }
        sections = {s['title']: s for s in gguf_tables([arm])}
        self.assertEqual(sections['Decode']['rows'][0]['label'], '4,096 tokens')
        self.assertEqual(sections['Decode']['rows'][0]['values'], [42.5])
        self.assertEqual(sections['Prefill']['rows'][0]['values'], [1000.0])

    def test_webhook_notification_fires_once_per_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            (state / 'notify-webhook.url').write_text('https://example.invalid/hook\n')
            run = state / 'runs' / 'abc' / '12345'
            run.mkdir(parents=True)
            calls = []

            class FakeResp:
                def read(self, n=-1): return b'ok'
                def __enter__(self): return self
                def __exit__(self, *a): return False

            def fake_open(req, timeout=15):
                calls.append(json.loads(req.data.decode()))
                return FakeResp()

            job = {'source': 'github.com/team/eng', 'release': {'label': 'v1', 'revision': 'a' * 40}}
            summary = {'status': 'improved', 'elapsed_seconds': 12.5}
            with patch('autobench.urlopen', side_effect=fake_open):
                self.assertTrue(autobench._notify_run_complete(state, 'abc', job, summary, run))
                self.assertFalse(autobench._notify_run_complete(state, 'abc', job, summary, run))
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['status'], 'improved')

    def test_cached_file_sha256_reuses_and_invalidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state'
            state.mkdir()
            target = Path(tmp) / 'model.gguf'
            target.write_bytes(b'first-version')
            first = autobench._cached_file_sha256(state, target)
            with patch('autobench.hashlib.file_digest', side_effect=AssertionError('should use cache')):
                self.assertEqual(autobench._cached_file_sha256(state, target), first)
            target.write_bytes(b'second-version-longer')
            second = autobench._cached_file_sha256(state, target)
            self.assertNotEqual(first, second)

    def test_worker_defers_on_exit_code_75_and_handles_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state'
            state.mkdir()
            with autobench.open_db(state / 'state.sqlite') as db:
                job_id = 'a' * 64
                job = {
                    'source': 'github.com/team/eng',
                    'release': {'label': 'v1', 'revision': 'b' * 40},
                    'profile': {
                        'command': ['/usr/bin/true'],
                        'baseline': {'revision': 'c' * 40},
                        'timeout_seconds': 1,
                    },
                }
                with db:
                    db.execute('INSERT INTO jobs VALUES (?, ?, ?, ?)',
                               (job_id, json.dumps(job), 'queued', 1.0))
                with patch('autobench.labflow_recovery_pending', return_value=False), \
                     patch('autobench._collect_environment', return_value={'platform_kind': 'test'}), \
                     patch('autobench._run_managed',
                           side_effect=autobench.subprocess.CalledProcessError(75, ['labflow'])):
                    autobench.run_job(db, state)
                row = db.execute('SELECT state FROM jobs WHERE id = ?', (job_id,)).fetchone()
                self.assertEqual(row[0], 'deferred')

                with patch('autobench.labflow_recovery_pending', return_value=False), \
                     patch('autobench._collect_environment', return_value={'platform_kind': 'test'}), \
                     patch('autobench._run_managed',
                           side_effect=autobench.subprocess.TimeoutExpired(['labflow'], 1)):
                    autobench.run_job(db, state)
                row = db.execute('SELECT state FROM jobs WHERE id = ?', (job_id,)).fetchone()
                self.assertEqual(row[0], 'failed')

    def test_pgid_timeout_and_stable_freeze_contract(self):
        with self.assertRaises(autobench.subprocess.TimeoutExpired):
            autobench._run_managed(
                [autobench.sys.executable, '-c', 'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)'],
                timeout=0.2, grace=0.1,
            )
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            job = {
                'source': 'github.com/team/eng',
                'release': {'label': 'v1', 'revision': 'b' * 40},
                'profile': {
                    'command': [autobench.sys.executable, str(Path(autobench.__file__).with_name('adapters') / 'openai-http.py')],
                    'baseline': {'revision': 'c' * 40, 'model_sha256': 'd' * 64},
                    'freeze_attempt': True,
                    'timeout_seconds': 300,
                },
            }
            r1, r2 = t / 'run1', t / 'run2'
            r1.mkdir(); r2.mkdir()
            c1 = json.loads(autobench._build_freeze_contract(job, r1).read_text())
            c2 = json.loads(autobench._build_freeze_contract(job, r2).read_text())
            self.assertEqual(c1, c2)
            self.assertNotIn(str(r1), json.dumps(c1))

    def test_worker_filters_jobs_by_gpu_and_passes_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state'
            state.mkdir()
            with autobench.open_db(state / 'state.sqlite') as db:
                for jid, gpu_id in (('1' * 64, '0'), ('2' * 64, '1')):
                    job = {
                        'source': 'github.com/team/eng',
                        'release': {'label': f'v{gpu_id}', 'revision': 'b' * 40},
                        'profile': {
                            'command': ['/usr/bin/true'],
                            'baseline': {'revision': 'c' * 40},
                            'gpu': gpu_id,
                        },
                    }
                    with db:
                        db.execute('INSERT INTO jobs VALUES (?, ?, ?, ?)',
                                   (jid, json.dumps(job), 'queued', float(gpu_id)))
                seen_cmds = []

                def fake_run(cmd, **kwargs):
                    seen_cmds.append(cmd)
                    run_dir = Path(cmd[-1])
                    (run_dir / 'result.json').write_text(json.dumps({'verdict': 'improved'}))

                with patch('autobench.labflow_recovery_pending', return_value=False), \
                     patch('autobench.detect_labflow', return_value=(True, {'protocol': 1})), \
                     patch('autobench._collect_environment', return_value={'platform_kind': 'test'}), \
                     patch('autobench._run_managed', side_effect=fake_run):
                    autobench.run_job(db, state, gpu='1')
                self.assertEqual(len(seen_cmds), 1)
                self.assertIn('--gpu', seen_cmds[0])
                self.assertIn('1', seen_cmds[0])
                self.assertIn('--timeout', seen_cmds[0])
                states = dict(db.execute('SELECT id, state FROM jobs').fetchall())
                self.assertEqual(states['1' * 64], 'queued')
                self.assertEqual(states['2' * 64], 'improved')

    def test_track_semver_filtering_and_stale_running_reconcile(self):
        self.assertTrue(autobench._semver_matches_track('v1.8.0', 'minor'))
        self.assertFalse(autobench._semver_matches_track('v1.8.1', 'minor'))
        self.assertTrue(autobench._semver_matches_track('v2.0.0', 'major'))
        self.assertFalse(autobench._semver_matches_track('v2.1.0', 'major'))
        self.assertTrue(autobench._semver_matches_track('v1.8.1', 'release'))

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / 'state'
            state.mkdir()
            with autobench.open_db(state / 'state.sqlite') as db:
                stale_id = '9' * 64
                job = {
                    'source': 'github.com/team/eng',
                    'release': {'label': 'v1', 'revision': 'b' * 40},
                    'profile': {'command': ['/usr/bin/true'], 'baseline': {'revision': 'c' * 40}},
                }
                with db:
                    db.execute('INSERT INTO jobs VALUES (?, ?, ?, ?)',
                               (stale_id, json.dumps(job), 'running', 1.0))
                with patch('autobench.labflow_recovery_pending', return_value=False):
                    autobench.run_job(db, state)
                row = db.execute('SELECT state FROM jobs WHERE id = ?', (stale_id,)).fetchone()
                self.assertEqual(row[0], 'failed')

    def test_standalone_mode_backends_and_compare(self):
        from harness.backends import docker_device_flags, get_backend
        self.assertEqual(get_backend('cuda')['visible_env'], 'CUDA_VISIBLE_DEVICES')
        self.assertEqual(docker_device_flags('cuda', gpu='1'), ['--gpus', 'device=1'])
        self.assertIn('--device=/dev/kfd', docker_device_flags('rocm', gpu='0'))
        self.assertFalse(autobench._should_use_labflow({'use_labflow': False}))
        self.assertTrue(autobench._should_use_labflow({'use_labflow': True}))
        for suite_name in ('speed-128k', 'coding-quick', 'niah', 'tool-calling'):
            suite = autobench.load_suite(suite_name)
            self.assertEqual(suite['name'], suite_name)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            job_file = out / 'job.json'
            job_file.write_text(json.dumps({
                'profile': {
                    'eval_cmd': [
                        autobench.sys.executable, '-c',
                        'import json; print(json.dumps({"results": {"gsm8k": {"exact_match": 0.85, "exact_match_stderr": 0.02}}}))',
                    ],
                },
            }))
            bridge = Path(__file__).with_name('adapters') / 'eval-bridge.py'
            autobench.subprocess.run([autobench.sys.executable, str(bridge), str(job_file), str(out)], check=True)
            res = json.loads((out / 'result.json').read_text())
            self.assertEqual(res['metrics']['gsm8k/exact_match']['matched'], 0.85)
            self.assertEqual(res['metrics']['gsm8k/exact_match_stderr']['matched'], 0.02)

        from harness.bench_prompts import document
        d1, c1 = document(200, seed=7)
        d2, c2 = document(200, seed=7)
        self.assertEqual(d1, d2)
        self.assertEqual(c1, c2)
        from adapters.benchmark_workloads import quality_suite_passed, quality_suite_status
        self.assertFalse(quality_suite_passed({'status': 'not_measured', 'retrieval': [{'passed': True}]}))
        self.assertEqual(quality_suite_status({'status': 'not_measured', 'retrieval': [{'passed': True}]}), 'unverified')
        self.assertEqual(quality_suite_status({'status': 'not_measured', 'retrieval': [{'passed': False}]}), 'failed')
        self.assertFalse(quality_suite_passed({}))
        self.assertFalse(quality_suite_passed({'status': 'measured', 'scored': 0, 'passed': 0}))
        self.assertTrue(quality_suite_passed({'status': 'measured', 'scored': 2, 'passed': 2, 'retrieval': [{'passed': True}]}))

    def test_strata_feed_resolves_relative_and_absolute_urls(self):
        import importlib.util
        import io
        import sys
        adapters_dir = str(Path(__file__).resolve().parent / 'adapters')
        if adapters_dir not in sys.path:
            sys.path.insert(0, adapters_dir)
        spec = importlib.util.spec_from_file_location(
            'strata_engine_test', Path(__file__).resolve().parent / 'adapters' / 'strata-engine.py'
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        feed = {
            'shape_engines': {
                'packages': [
                    {
                        'shape': 'inkling2', 'platform': 'windows-x86_64', 'backend': 'hip',
                        'archs': ['gfx1201'], 'url': 'strata-inkling-0.1.83.tar.gz', 'sha256': 'a' * 64,
                    }
                ]
            }
        }
        class _Resp(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass
        with patch.object(mod, 'urlopen', return_value=_Resp(json.dumps(feed).encode())):
            pkg = mod.fetch_feed_package('v0.2.33')
        self.assertEqual(
            pkg['url'],
            'https://github.com/Niko1221/Strata/releases/download/v0.2.33/strata-inkling-0.1.83.tar.gz',
        )


if __name__ == '__main__':
    unittest.main()
