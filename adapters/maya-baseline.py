"""Measure a pinned Maya build using the existing Maya-XS workload."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer

if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
    raise RuntimeError('GPU lease required (AUTOBENCH_LEASE)')

job_path, output = map(Path, sys.argv[1:])
job = json.loads(job_path.read_text())
profile = job['profile']
fixture = Path(profile['fixture'])
pin = job['release']['revision']
artifact = Path(profile['reuse_builds'][pin])
actual = subprocess.check_output(['git', '-C', artifact / 'source', 'rev-parse', 'HEAD'],
                                 text=True, timeout=15).strip()
if actual != pin:
    raise ValueError('Prepared Maya revision differs from the requested revision')
engine = (artifact / 'build/maya-hy4').resolve(strict=True)
pack = fixture / 'maya-hy4'
tokenizer = Tokenizer.from_dir(pack / 'tokenizer')
template = ChatTemplate(pack / 'tokenizer/chat_template.jinja')
image = profile['image']
router = os.environ.get('AUTOBENCH_ROUTER_CONTAINER', '')
running = subprocess.check_output(['docker', 'inspect', '--format', '{{.State.Running}}', router],
                                  text=True, timeout=30)
if running.strip() == 'true':
    subprocess.run(['docker', 'stop', '-t', '120', router], check=True, timeout=140)

command = [
    'docker', 'run', '--pull', 'never', '--rm', '--init', '-i', '--network', 'none',
    '--memory', '19g', '--memory-swap', '19g', '--device', '/dev/dxg',
    '--label', 'labflow.job=' + os.environ['LABFLOW_JOB'],
    '--label', 'autobench.labflow-job=' + os.environ['LABFLOW_JOB'],
    '-e', 'HSA_ENABLE_DXG_DETECTION=1',
    '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
    '-v', f'{fixture}:{fixture}:ro', '-v', f'{engine}:/autobench-engine:ro',
    image, '/autobench-engine', '--pack', str(pack), '--gpus', '0', '--max-context', '4096',
    '--chunk', '256', '--reserve-gb', '1.5', '--kv', 'auto', '--vision', 'off', '--serve',
]
samples = []
started = time.monotonic()
with (output / 'engine.log').open('w') as log, (output / 'samples.jsonl').open('w') as ledger, subprocess.Popen(
    command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
) as worker:
    try:
        for line in worker.stdout:
            if line.startswith('READY '):
                break
        else:
            raise RuntimeError('Maya exited before ready. See engine.log.')
        startup = time.monotonic() - started
        for subject in ('volcanoes', 'honeybees', 'tides', 'rainbows', 'glaciers', 'coral reefs'):
            prompt = template.render(
                [{'role': 'user', 'content': f'Explain how {subject} work in two short sentences.'}],
                enable_thinking=False)
            ids = ','.join(map(str, tokenizer.encode(prompt, parse_special=True)))
            worker.stdin.write(f'GEN 24 temperature=0.9 top_p=1.0 top_k=0 seed=572 {ids}\n')
            worker.stdin.flush()
            tokens = []
            for line in worker.stdout:
                if line.startswith('T '):
                    tokens.append(int(line.split()[1]))
                elif line.startswith('DONE '):
                    _, count, prompt_count, prefill_ms, decode_ms, finish, *_ = line.split()
                    if finish == 'cancel' or int(count) < 8 or float(decode_ms) <= 0:
                        raise RuntimeError(f'Incomplete Maya sample for {subject}')
                    sample = {'topic': subject, 'prompt_tokens': int(prompt_count),
                              'output_tokens': int(count), 'prefill_ms': float(prefill_ms),
                              'decode_toks': 1000 * int(count) / float(decode_ms),
                              'text': tokenizer.decode(tokens)}
                    samples.append(sample)
                    print(json.dumps(sample), file=ledger, flush=True)
                    break
                elif line.startswith('ERR '):
                    raise RuntimeError(line.strip())
            else:
                raise RuntimeError('Maya exited during a sample. See engine.log.')
    finally:
        if worker.poll() is None:
            try:
                worker.stdin.write('QUIT\n')
                worker.stdin.flush()
            except BrokenPipeError:
                pass
    if worker.wait(timeout=90):
        raise RuntimeError('Maya exited with an error. See engine.log.')
result = {
    'verdict': 'inconclusive',
    'reason': 'Six short prompts on the pinned Maya-XS text fixture at 4K context. Quality qualification is pending.',
    'metrics': {
        'Decode (tok/s)': {'baseline': round(statistics.median(s['decode_toks'] for s in samples), 3)},
        'Prompt time (ms)': {'baseline': round(statistics.median(s['prefill_ms'] for s in samples), 3)},
        'Startup (s)': {'baseline': round(startup, 3)},
    },
}
(output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
