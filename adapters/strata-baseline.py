"""Repeat the pinned Windows-native Strata workload in a fresh Labflow run."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

job_file, output = map(Path, sys.argv[1:])
profile = json.loads(job_file.read_text())['profile']
fixture = Path(profile['fixture'])
output = output.resolve()
suite = output / 'strata'
if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
    raise RuntimeError('GPU lease required (AUTOBENCH_LEASE)')

for filename, expected in profile['checksums'].items():
    with Path(filename).open('rb') as artifact:
        if hashlib.file_digest(artifact, 'sha256').hexdigest() != expected:
            raise ValueError(f'Strata artifact checksum mismatch for {filename}')

suite.mkdir()
for name in ('trial.py', 'prompts.py'):
    shutil.copyfile(fixture / name, suite / name)
shutil.copytree(fixture / 'pinned', suite / 'pinned', ignore=shutil.ignore_patterns('__pycache__'))
sys.path.insert(0, str(suite))
os.chdir(suite)
from trial import strata

powershell = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
script = (fixture / 'devices.ps1').read_text()
encoded = base64.b64encode(script.encode('utf-16le')).decode()
env = dict(os.environ, HIP_VISIBLE_DEVICES='1')
env['WSLENV'] = ':'.join(filter(None, [env.get('WSLENV'), 'HIP_VISIBLE_DEVICES/w']))
device = json.loads(subprocess.check_output(
    [powershell, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
    env=env, text=True, timeout=30))
if len(device['gpus']) != 1 or 'RX 9070 XT' not in device['gpus'][0]['name']:
    raise RuntimeError('Strata benchmark requires the RX 9070 XT')
Path('device-selected.json').write_text(json.dumps(device, indent=2))

router = os.environ.get('AUTOBENCH_ROUTER_CONTAINER', '')
running = subprocess.check_output(
    ['docker', 'inspect', '--format', '{{.State.Running}}', router], text=True, timeout=30)
if running.strip() == 'true':
    subprocess.run(['docker', 'stop', '-t', '120', router], check=True, timeout=140)

samples = []
with strata('strata-baseline', 'dspark') as generate:
    generate('warmup', 0)
    with Path('samples.jsonl').open('w') as ledger:
        for repeat in range(1, 4):
            row = generate('code', repeat)
            if (row['generated_tokens'] <= 1 or row['finish'] not in ('stop', 'length')
                    or min(row['decode_s'], row['prefill_s']) <= 0):
                raise RuntimeError(f"Invalid Strata sample: {row['done']}")
            samples.append(row)
            print(json.dumps(row), file=ledger, flush=True)

result = {
    'verdict': 'inconclusive',
    'reason': 'Windows-native Strata with DSpark and the pinned SQ-15 pack at 4K context. '
              'Three scored timing calls after warmup. See strata/samples.jsonl for raw outputs.',
    'metrics': {
        'Decode (tok/s)': {'baseline': round(sum(s['generated_tokens'] - 1 for s in samples)
                                             / sum(s['decode_s'] for s in samples), 3)},
        'Prefill (tok/s)': {'baseline': round(sum(s['eval_prompt_tokens'] for s in samples)
                                              / sum(s['prefill_s'] for s in samples), 3)},
        'TTFT (s)': {'baseline': round(statistics.median(s['first_token_s'] for s in samples), 3)},
    },
}
(output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
