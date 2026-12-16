import argparse
import contextlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from harness import tracker


class TrackerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)
        self.out = self.state / 'tracker' / 'daily'

    def attempt(self, n, change=None):
        path = self.state / 'runs' / 'job' / str(1700000000000000000+n*1000000000)
        path.mkdir(parents=True)
        stats = dict(median=42, iqr=1, n_launches=4, n_samples=12)
        rows = [dict(metric=m, length=4096, status='faster' if m=='decode' else 'no_change',
                     sigma_source='registry', ratio=1.1 if m=='decode' else 1,
                     ci_low=1.05 if m=='decode' else .99, ci_high=1.12 if m=='decode' else 1.01,
                     mde=.02, delta_threshold=.03, baseline=stats, candidate=dict(stats))
                for m in tracker.METRICS]
        recipe = dict(source='github.com/ggml-org/llama.cpp', job_id='job', backend='rocm',
                      baseline_revision='a'*40, revision='b'*40, release='v1', summary=rows,
                      verdict=dict(overall='faster'), contention=dict(invalid=False),
                      preflight=dict(decision='allow'), quality=dict(baseline=dict(passed=True),
                      candidate=dict(passed=True)), subject=dict(recipe_matched=True),
                      config=dict(effective_match=True, effective=dict(n_ctx=8192),
                                  baseline_effective=dict(n_ctx=8192), sampling=dict(seed=42)),
                      environment=dict(platform_kind='linux-amd', kernel='linux', cpu='cpu',
                                       gpu=dict(name='gpu', driver_version='v1')),
                      workload=dict(prompt_sha256='f'*64, context_size=8192, cache_prompt=False,
                                    context_decode_tokens=64, lengths=[4096]))
        for role, c in [('baseline','a'), ('candidate','b')]:
            recipe['subject'][role] = dict(engine=dict(commit_sha=c*40, binary_sha256=c*64,
                build=dict(cmake_flags=['HIP'])), model=dict(sha256='e'*64))
        if change:
            change(recipe)
        (path/'recipe.json').write_text(json.dumps(recipe))
        (path/'result.json').write_text(json.dumps(dict(samples=[
            dict(metric=m, source='client' if m=='ttft' else 'server', t_start=n,
                 arm=arm, length=4096, prompt_n=4096, cache_n=0, predicted_n=64, launch=i, rep=j)
            for m in tracker.METRICS for arm in ('baseline','candidate') for i in range(4) for j in range(3)])))
        return path

    def build(self, pin=None, paths=()):
        args = argparse.Namespace(state=self.state, profile='daily', paths=paths, pin=pin, primary=None)
        with contextlib.redirect_stdout(io.StringIO()):
            tracker.run(args)
        return json.loads((self.out/'index.json').read_text())

    def test_profile_rebuild_queue_and_exclusions(self):
        a = self.attempt(1)
        self.attempt(2, lambda r:r['environment']['gpu'].update(driver_version='v2'))
        self.attempt(3, lambda r:r['subject']['candidate']['model'].update(sha256='9'*64))
        self.attempt(4, lambda r:r['summary'][0].update(sigma_source='stale_registry'))
        self.attempt(5)
        failure = self.state / 'ab' / 'later'
        failure.mkdir(parents=True)
        (failure/'summary.json').write_text(json.dumps(dict(status='failed', job=dict(
            source='github.com/ggml-org/llama.cpp', release=dict(revision='b'*40)))))
        db = sqlite3.connect(self.state/'state.sqlite')
        db.execute('create table jobs(id text, state text)')
        db.execute("insert into jobs values('job','failed')")
        db.execute('create table releases(source text, payload text)')
        for files in (None, [{'hash':'a'}], [{'hash':'b'}]):
            db.execute('insert into releases values(?,?)', ('github.com/ggml-org/llama.cpp',
                json.dumps(dict(revision='b'*40, label='v1', files=files))))
        db.commit()
        db.close()
        first = self.build(a/'recipe.json', [a,a])
        self.assertEqual(first, self.build())
        self.assertEqual(len(first['last_valid']), 1)
        self.assertEqual(len(first['releases']), 3)
        self.assertEqual(sum(bool(r['attempt']) for r in first['releases']), 1)
        self.assertEqual([x['decision'] for x in first['attempts']], ['Retest','Upgrade candidate']+['Retest']*4)
        self.assertEqual(first['attempts'][1]['queue'], 'failed')
        (self.state/'autobench-recovery.json').touch()
        self.assertTrue(all(x['decision']=='Blocked' for x in self.build()['attempts']))

    def test_gates(self):
        a = self.attempt(1)
        self.attempt(2, lambda r:r.update(quality=None))
        self.attempt(3, lambda r:r['quality']['candidate'].update(passed=False))
        self.attempt(4, lambda r:r['summary'].pop())
        self.attempt(5, lambda r:r.update(lease=dict(labflow=dict(restore=dict(canary_ok=False)))))
        self.attempt(6, lambda r:r['contention'].update(invalid=True))
        self.attempt(7, lambda r:r['summary'][1].update(status='slower'))
        self.attempt(8, lambda r:r.update(preflight=dict(decision='refuse')))
        self.attempt(9, lambda r:r['workload'].update(prompt_sha256='1'*64))
        self.assertEqual([x['decision'] for x in self.build(a/'recipe.json')['attempts']][::-1],
            ['Retest','Check quality','Hold','Retest','Blocked','Retest','Hold','Blocked','Retest'])

    def test_duplicate_samples_and_invalid_input(self):
        a = self.attempt(1, lambda r:r.update(release='</script><script>alert(1)</script>'))
        b = self.attempt(2)
        (b/'result.json').write_bytes((a/'result.json').read_bytes())
        (self.state/'ab'/'bad').mkdir(parents=True)
        (self.state/'ab'/'bad'/'summary.json').write_text('{')
        index = self.build(a/'recipe.json')
        self.assertEqual(len(index['errors']), 1)
        self.assertIn('Duplicate', index['attempts'][0]['note'])
        self.assertNotIn('<script>alert', (self.out/'index.html').read_text())

    def test_truncated_samples_and_labflow_recovery(self):
        a = self.attempt(1)
        b = self.attempt(2)
        result = json.loads((b/'result.json').read_text())
        result['samples'].pop()
        (b/'result.json').write_text(json.dumps(result))
        index = self.build(a/'recipe.json')
        self.assertIn('Raw samples', index['attempts'][0]['issue'])
        (self.state/'gpu-0').mkdir()
        (self.state/'gpu-0'/'recovery.json').touch()
        config = self.out/'profile.json'
        config.write_text(json.dumps(dict(json.loads(config.read_text()), labflow_state=str(self.state))))
        self.assertTrue(self.build()['pending'])

    def test_empty_and_unpinned(self):
        self.assertEqual(self.build()['errors'], [])
        self.attempt(1)
        self.attempt(2)
        self.assertEqual(self.build()['last_valid'], [])
