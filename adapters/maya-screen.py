"""Compare two prepared Project Maya releases on the same local GGUF pack."""

import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def run(job, output):
    if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
        raise RuntimeError('Maya comparisons require a GPU lease (AUTOBENCH_LEASE)')
    router = os.environ.get('AUTOBENCH_ROUTER_CONTAINER', '')
    running = subprocess.check_output(
        ['docker', 'inspect', '--format', '{{.State.Running}}', router], text=True, timeout=30)
    if running.strip() == 'true':
        subprocess.run(['docker', 'stop', '-t', '120', router], check=True, timeout=140)
    # Labflow restores the original router and loaded models after the comparison.
    profile = job['profile']
    fixture = Path(profile['fixture'])
    pins = [profile['baseline']['revision'], job['release']['revision']]
    for label, revision in zip(('baseline', 'candidate', 'control'), [*pins, pins[0]]):
        engine = output / revision / 'build' / 'maya-hy4'
        checkout = output / revision / 'source'
        head = subprocess.check_output(['git', '-C', checkout, 'rev-parse', 'HEAD'], text=True)
        if head.strip() != revision:
            raise RuntimeError(f'Unexpected engine source for {label}')
        attempt = output / label
        attempt.mkdir()
        context_size = str(profile.get('context_size', 4096))
        subprocess.run([HERE / 'maya-smoke.sh', fixture, attempt, engine, context_size], check=True)

    # Two arithmetic tokens give a compatibility result only.
    result = {'verdict': 'inconclusive', 'stage': 'matched compatibility',
              'reason': 'Both releases passed arithmetic. The two-token response cannot qualify speed.',
              'attempts': ['baseline', 'candidate', 'control']}
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    path, output = map(Path, sys.argv[1:])
    run(json.loads(path.read_text()), output)
