"""Compare pinned native Maya launches under one Labflow reservation."""
import base64
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
import time
from urllib.request import urlopen

here = Path(__file__).resolve().parent
root = Path.home() / 'models/amd-llm'
control_dir = here.parent / 'inkling-abliterated-16g-20261201-031613'
engine = root / 'engine-update-20261130/maya-build'
weights = root / 'maya-inkling-q4'
image = 'sha256:c69f0a392000f8f9fc1897db39fcb6f684c0230d38fc847eb8a1155fcba28b02'
sys.path.insert(0, str(here.parent / 'inkling-128k-hillclimb/windows11pro-hip'))
from power import PS, state

unit = ['systemctl', '--user']
screen = [(key, 128) for _ in range(2) for key in ('4096', 'hold-maintenance', 'hold-software')]
screen += [('16384', 128)] * 2
sweep = [(str(window), 128) for window in (4096, 8192, 16384, 32768, 65536, 131072)]
quality = [('arithmetic', 128), ('held-reason', 256), ('held-tool', 256), ('held-tool-result', 256),
           ('retrieve-half', 64), ('retrieve-near-full', 64)]
baseline = {'room': 1152, 'chunk': 4096, 'env': {'IK2_STAGE': '32'}}
levers = [('chunk5120', {'chunk': 5120}), ('reserve960', {'room': 960}), ('prefetch8', {'env': {'IK2_AHEAD': '8'}})]

def save(path, content):
    path.write_text(json.dumps(content, indent=2) + '\n')

def log(message):
    print(message, flush=True)
    with (here / 'PLAN.md').open('a') as file:
        print(f'\n- {datetime.now(timezone.utc).isoformat(timespec="seconds")} {message}', file=file)

def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

def read_optional(path):
    return json.loads(path.read_text()) if path.exists() else {}

def api(path):
    with urlopen('http://127.0.0.1:18892/' + path, timeout=4) as response:
        return json.load(response)

def service():
    return {
        'models': [model['id'] for model in api('v1/models')['data']],
        'windows': [slot['n_ctx'] for slot in api('slots')],
    }

def idle(out, stage):
    source = (here / 'windows-sample.ps1').read_text().replace('SAMPLEINTERVAL', '1').replace('SAMPLECOUNT', '3')
    encoded = base64.b64encode(source.encode('utf-16le')).decode()
    for _ in range(3):
        result = sp.run([PS, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                        capture_output=True, text=True, timeout=30, check=True)
        rows = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        with (out / f'host-{stage}.jsonl').open('a') as file:
            for row in rows:
                print(json.dumps(row), file=file)
        gpu = [max((item['pct'] for item in row['gpu'] if item['engine'].lower() in ('compute', '3d', 'copy')),
                   default=0) for row in rows]
        if len(rows) == 3 and all(row['cpu_pct'] is not None for row in rows):
            if median(row['cpu_pct'] for row in rows) < 25 and median(gpu) < 15:
                return
        time.sleep(2)
    raise RuntimeError(f'Host busy or counters missing at {stage}')

def arm(name, settings, panel):
    out = here / 'arms' / name
    out.mkdir(parents=True)
    cfg = dict(cap_mib=16384, window=131072, draft='off', panel=panel, **settings)
    save(out / 'config.json', cfg)
    progress = {'state': 'running', 'arm': name, 'requests': len(panel)}
    save(here / 'progress.json', progress)
    print(f'Starting {name}', flush=True)
    before = state()
    idle(out, 'before')
    job = os.environ['LABFLOW_JOB']
    command = ['docker', 'run', '--rm', '--init', '--name', 'inkling-hillclimb-' + job[:10],
               '--label', f'autobench.labflow-job={job}', '--network', 'none', '--device', '/dev/dxg',
               '--memory', '20g', '--memory-swap', '20g', '--ulimit', 'memlock=-1:-1',
               '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HSA_ENABLE_DXG_DETECTION=1', '-e', 'HOME=/tmp']
    for host, target in ((out, '/arm'), (here, '/study:ro'), (weights, '/weights:ro'),
                         (engine, '/engine:ro'), ('/usr/lib/wsl/lib/libdxcore.so', '/usr/lib/libdxcore.so:ro')):
        command.extend(['-v', f'{host}:{target}'])
    command.extend([image, 'python3', '/study/arm.py'])
    save(out / 'launch.json', command)
    with (out / 'runner.log').open('w') as runner:
        rc = sp.run(command, stdout=runner, stderr=sp.STDOUT).returncode
    after = state()
    idle(out, 'after')
    guard = read_optional(out / 'guard.json')
    startup = read_optional(out / 'startup.json')
    rows = read_lines(out / 'samples.jsonl')
    peak = guard.get('peak_mib')
    valid = (rc == 0 and before == after and len(rows) == len(panel) and peak is not None
             and peak < 16384 and not guard.get('guard_errors'))
    by_length = defaultdict(list)
    for row in rows:
        if not row['case'].startswith('retrieve-') and row['input'] >= 3616:
            by_length[row['input']].append(row)
    timings = {}
    for length, group in sorted(by_length.items()):
        timings[str(length)] = {
            key: median(values) if (values := [row[key] for row in group if row[key] is not None]) else None
            for key in ('decode', 'prefill', 'ttft')
        } | {'n': len(group)}
    result = dict(name=name, valid=valid, returncode=rc, peak_mib=peak, guard=guard,
                  startup_s=startup.get('ready_s'), power_before=before, power_after=after, timings=timings)
    save(out / 'result.json', result)
    with (here / 'ledger.jsonl').open('a') as file:
        print(json.dumps(result), file=file)
    log(f'{name}: {json.dumps(result)}')
    return result, rows

def compare(left, trial, right):
    a, b, c = (item[0] for item in (left, trial, right))
    if not all(result['valid'] for result in (a, b, c)):
        return {'accepted': False, 'reason': 'incomplete or invalid arm'}
    exact = all(x['ids'] == y['ids'] == z['ids'] for x, y, z in zip(left[1], trial[1], right[1]))
    gains = {}
    for length in a['timings']:
        for metric in ('decode', 'prefill', 'ttft'):
            values = [result['timings'][length][metric] for result in (a, b, c)]
            if any(value is None or value <= 0 for value in values):
                return {'accepted': False, 'reason': 'missing timing'}
            first, candidate, last = values
            ratio = min(first, last) / candidate if metric == 'ttft' else candidate / max(first, last)
            gains[f'{length}/{metric}'] = round(100 * (ratio - 1), 3)
    keep = (exact and b['peak_mib'] <= 16128 and min(gains.values()) >= -3
            and any(gain > 3 for key, gain in gains.items() if not key.endswith('/ttft')))
    return {'accepted': keep, 'exact': exact, 'change_vs_faster_control_pct': gains,
            'headroom_mib': 16384 - b['peak_mib']}

def campaign():
    settings = baseline
    first = lead = arm('control-start', settings, screen)
    if not first[0]['valid']:
        raise RuntimeError('Fresh control failed')
    decisions = []
    for name, change in levers:
        settings_trial = {**settings, **change, 'env': settings['env'] | change.get('env', {})}
        trial = arm(name, settings_trial, screen)
        follow = arm(name + '-control', settings, screen)
        check = compare(lead, trial, follow)
        repeat = None
        if check['accepted']:
            trial = arm(name + '-repeat', settings_trial, screen)
            final = arm(name + '-final-control', settings, screen)
            repeat = compare(follow, trial, final)
            follow = final
        keep = check['accepted'] and repeat is not None and repeat['accepted']
        decision = {'name': name, 'accepted': keep, 'first': check, 'repeat': repeat}
        decisions.append(decision)
        save(here / 'decisions.json', decisions)
        log(f'{name} decision: {json.dumps(decision)}')
        if keep:
            settings, lead = settings_trial, trial
        else:
            lead = follow
    save(here / 'screen-selection.json', settings)
    arm('capacity-control', baseline, sweep + quality)
    if settings != baseline:
        arm('capacity-candidate', settings, sweep + quality)

def main():
    job = os.environ['LABFLOW_JOB']
    owner = json.loads((Path.home() / '.local/state/labflow/owner.json').read_text())
    if owner['job_id'] != job:
        raise RuntimeError('Expected ownership of the shared GPU')
    pinned = json.loads((control_dir / 'best-config.json').read_text())
    engine_sha = hashlib.file_digest((engine / 'maya-ik2').open('rb'), 'sha256').hexdigest()
    expected = '343fcf81110c6beb187ca82fcb4baa953d678d9518dfc83b6b82595b972c66b2'
    if engine_sha != expected:
        raise RuntimeError('Installed engine binary differs from the deployed control')
    save(here / 'pins.json', {'engine_sha256': engine_sha, 'image': image,
                            'model': pinned['model'], 'audited_model_sha256': pinned['model_sha256']})
    preflight = json.loads(sp.check_output(['local-llm-preflight', '--json'], text=True))
    save(here / 'preflight.json', preflight)
    active = preflight['active_gpu_units']
    if set(active) - {'t3-local-kintsugi.service'} or preflight['memory']['warnings']:
        raise RuntimeError('An unrelated GPU service is active or host memory is constrained')
    previous = service() if active else None
    save(here / 'service-before.json', previous)
    if previous:
        deadline = time.monotonic() + 180
        while any(slot['is_processing'] for slot in api('slots')):
            if time.monotonic() > deadline:
                raise RuntimeError('Kintsugi did not drain before the reservation deadline')
            time.sleep(2)
    try:
        if previous:
            sp.run(['local-llm-preflight', '--free-gpu'], check=True)
            if sp.run(unit + ['is-active', '--quiet', 't3-local-kintsugi.service']).returncode == 0:
                raise RuntimeError('Kintsugi failed to release the GPU')
        campaign()
    finally:
        if previous:
            sp.run(unit + ['start', 't3-local-kintsugi.service'], check=True)
            deadline = time.monotonic() + 180
            while True:
                try:
                    current = service()
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(2)
            save(here / 'service-restored.json', {'same': previous == current, 'service': current})
            if previous != current:
                raise RuntimeError('Kintsugi did not restore its original model and context')

if __name__ == '__main__':
    main()
