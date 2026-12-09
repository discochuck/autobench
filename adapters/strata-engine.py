"""Stage and benchmark two Windows-native Strata releases across 4K-128K context."""

import base64
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import threading
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from autobench import SHA, write
from benchmark_workloads import judge_gguf_screen
from harness import bench_prompts

REPO_ROOT = 'https://github.com/Niko1221/Strata'
ROUTER = os.environ.get('AUTOBENCH_ROUTER_CONTAINER', '')
POWERSHELL = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'


def checked_file(path, expected):
    with Path(path).open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'Checksum mismatch for {Path(path).name}: {actual} != {expected}')


def fetch_feed_package(tag, *, shape='inkling2', platform='windows-x86_64', backend='hip', arch='gfx1201'):
    url = f'{REPO_ROOT}/releases/download/{tag}/strata-feed.json'
    req = Request(url, headers={'User-Agent': 'autobench/1'})
    with urlopen(req, timeout=30) as response:
        feed = json.load(response)
    for item in feed.get('shape_engines', {}).get('packages', []):
        if (item.get('shape') == shape and item.get('platform') == platform
                and item.get('backend') == backend and arch in item.get('archs', [])):
            return item
    raise ValueError(f'No {shape}/{platform}/{backend}/{arch} package in Strata {tag} feed')


def stage_feed_archive(cache_dir, pkg, extract_dir):
    sha = pkg['sha256']
    if not re.fullmatch(r'[a-f0-9]{64}', sha):
        raise ValueError('Invalid SHA-256 in Strata feed')
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / f'strata-{pkg["shape"]}-{sha[:16]}.tar.gz'
    if archive.is_file():
        try:
            checked_file(archive, sha)
        except ValueError:
            archive.unlink(missing_ok=True)
    if not archive.is_file():
        part = archive.with_suffix('.part')
        try:
            subprocess.run(
                ['curl', '--fail', '--silent', '--show-error', '--location',
                 '--max-time', '300', '--max-filesize', '600000000',
                 '--output', str(part), pkg['url']],
                check=True,
            )
            checked_file(part, sha)
            part.replace(archive)
        finally:
            part.unlink(missing_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as bundle:
        bundle.extractall(extract_dir, filter='data')
    exes = list(extract_dir.rglob('strata-inkling.exe'))
    if len(exes) != 1 or not exes[0].is_file():
        raise ValueError(f'Expected one strata-inkling.exe in {archive.name}')
    return exes[0].resolve()


def prepare(job, output):
    profile = job['profile']
    pin = profile['baseline']
    release = job['release']
    revision = release['revision']
    tag = release['label']
    if not SHA.fullmatch(revision):
        raise ValueError('Candidate Strata revision must be pinned')

    model = Path(profile['fixture']).resolve(strict=True)
    baseline_exe = Path(pin['exe']).resolve(strict=True)
    checked_file(baseline_exe, pin['exe_sha256'])

    same_release = revision == pin['revision']
    provenance = {'baseline_exe': str(baseline_exe), 'baseline_sha256': pin['exe_sha256']}
    if same_release:
        candidate_exe = baseline_exe
    else:
        pkg = fetch_feed_package(tag, shape=profile.get('shape', 'inkling2'))
        cache_dir = output.parents[2] / 'artifacts'
        ntfs_root = Path(profile.get('windows_stage_root', '/mnt/c/Users/chuck/strata-bench/autobench-staging'))
        if ntfs_root.parent.is_dir():
            extract_dir = ntfs_root / pkg['sha256'][:16]
            existing = list(extract_dir.rglob('strata-inkling.exe')) if extract_dir.is_dir() else []
            if len(existing) == 1 and existing[0].is_file():
                candidate_exe = existing[0].resolve()
            else:
                candidate_exe = stage_feed_archive(cache_dir, pkg, extract_dir)
        else:
            candidate_exe = stage_feed_archive(cache_dir, pkg, output / 'candidate-runtime')
        provenance['candidate_package'] = {
            'url': pkg['url'], 'sha256': pkg['sha256'],
            'version': pkg.get('version'), 'build_id': pkg.get('build_id'),
        }

    write(output / 'strata-staging.json', {
        'baseline_exe': str(baseline_exe),
        'candidate_exe': str(candidate_exe),
        'model': str(model),
        'same_release': same_release,
        'provenance': provenance,
    })


def load_tokenizer(profile):
    vendor = Path(profile['vendor_terminal']).resolve(strict=True)
    sys.path.insert(0, str(vendor))
    sys.path.insert(0, str(vendor / 'tools'))
    from serve.frontend import ChatTemplate
    from serve.inkling_dialect import InklingDialect
    from strata_tokenizer import Tokenizer

    tok_dir = Path(profile['tokenizer_dir']).resolve(strict=True)
    vocab = json.loads((tok_dir / 'vocab.json').read_text())
    tokens = sorted(vocab, key=vocab.__getitem__)
    merges = (tok_dir / 'merges.txt').read_text().split('\n')
    types = json.loads((tok_dir / 'token_type.json').read_text())
    meta = json.loads((tok_dir / 'tokenizer.json').read_text())
    tok = Tokenizer(tokens, merges, types, meta['pre'], meta['special_ids'])
    template = ChatTemplate(tok_dir / 'chat_template.jinja')
    return tok, template, InklingDialect


def measure_arm(exe_path, model_path, tok, template, InklingDialect, *,
                label, ctx, prefill_lengths, decode_tokens, context_decode_tokens,
                run_retrieval, arm_dir, extra_args):
    arm_dir.mkdir(parents=True, exist_ok=True)
    native_model = subprocess.check_output(['wslpath', '-w', str(model_path)], text=True).strip()
    env = dict(os.environ, HIP_VISIBLE_DEVICES='1')
    env['WSLENV'] = ':'.join(filter(None, [env.get('WSLENV'), 'HIP_VISIBLE_DEVICES/w']))
    sampler_ps = (
        r"Get-Counter -Counter '\GPU Adapter Memory(*)\Dedicated Usage' "
        r"-SampleInterval 1 -MaxSamples 7200 | ForEach-Object { "
        r"@{time=$_.Timestamp.ToUniversalTime().ToString('o');"
        r"adapters=@($_.CounterSamples | Where-Object {$_.Status -le 1} | "
        r"ForEach-Object {@{id=$_.InstanceName;bytes=$_.CookedValue}})} "
        r"| ConvertTo-Json -Depth 6 -Compress }"
    )
    encoded = base64.b64encode(sampler_ps.encode('utf-16le')).decode()
    cmd = [
        str(exe_path), '--native', native_model, '--serve',
        '--gpu', '0', '--gpus', '1',
        '--max-context', str(ctx), '--parallel', '1',
        '--draft', 'on', *extra_args,
    ]
    write(arm_dir / 'launch.json', {'argv': cmd, 'label': label, 'ctx': ctx})

    def encode_user(text):
        rendered = template.render([{'role': 'user', 'content': text}], reasoning_effort='none')
        return tok.encode(rendered, parse_special=True)

    warmup_ids = encode_user('Answer with just the word ready.')
    short_ids = encode_user('Reply with the single word: ready')
    panel_ids = [encode_user(p) for p in bench_prompts.PROMPTS[:4]]
    filler = tok.encode(' '.join(f'Archive entry {i}: the label was blue.' for i in range(45000)))

    def exact_prompt_ids(length, code=None):
        if code is not None:
            middle = tok.encode(f'\nThe archive calibration code is {code}.\n')
            rendered = template.render(
                [{'role': 'user', 'content': 'DOCUMENT_MARKER\nReturn only the archive calibration code.'}],
                reasoning_effort='none',
            )
            prefix, suffix = rendered.split('DOCUMENT_MARKER')
            head = tok.encode(prefix, parse_special=True)
            tail = tok.encode(suffix, parse_special=True)
            left = length // 2 - len(head)
            right = length - len(head) - left - len(middle) - len(tail)
            ids = head + filler[:left] + middle + filler[left:left + right] + tail
        else:
            rendered = template.render(
                [{'role': 'user', 'content': 'DOCUMENT_MARKER\nSummarize the archive entries concisely.'}],
                reasoning_effort='none',
            )
            prefix, suffix = rendered.split('DOCUMENT_MARKER')
            head = tok.encode(prefix, parse_special=True)
            tail = tok.encode(suffix, parse_special=True)
            body_len = length - len(head) - len(tail)
            ids = head + filler[:body_len] + tail
        if len(ids) != length:
            raise RuntimeError(f'Prepared prompt length {len(ids)} != requested {length}')
        return ids

    vram_log = arm_dir / 'vram.jsonl'
    peak_mib = 0.0
    headroom_ok = True
    started = time.time()
    t_boot = time.monotonic()

    with (vram_log.open('w') as sensor_log,
          (arm_dir / 'sensor.stderr').open('w') as sensor_err,
          (arm_dir / 'engine.log').open('w') as engine_err,
          (arm_dir / 'protocol.log').open('w') as trace):
        sampler = subprocess.Popen(
            [POWERSHELL, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
            stdout=sensor_log, stderr=sensor_err, env=env,
        )
        try:
            for _ in range(15):
                if vram_log.stat().st_size:
                    break
                time.sleep(1)
            else:
                raise RuntimeError('Windows dedicated VRAM telemetry unavailable')

            with subprocess.Popen(
                cmd, cwd=exe_path.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=engine_err, text=True, env=env,
            ) as worker:
                lines = queue.Queue()

                def reader():
                    for line in worker.stdout:
                        lines.put(line.strip())
                    lines.put(None)

                threading.Thread(target=reader, daemon=True).start()

                def sample_vram():
                    nonlocal peak_mib, headroom_ok
                    if sampler.poll() is not None or time.time() - vram_log.stat().st_mtime > 15:
                        raise RuntimeError('Windows VRAM telemetry stopped')
                    raw_lines = vram_log.read_text().splitlines()
                    if len(raw_lines) > 1:
                        adapters = json.loads(raw_lines[-2]).get('adapters') or []
                        if adapters:
                            used_mib = max(row['bytes'] for row in adapters) / (2**20)
                            peak_mib = max(peak_mib, used_mib)
                            if used_mib >= 16128:
                                headroom_ok = False
                                raise RuntimeError(f'VRAM headroom exhausted ({used_mib:.0f} MiB)')

                def read_line():
                    deadline = time.monotonic() + 1800
                    while True:
                        sample_vram()
                        try:
                            line = lines.get(timeout=0.5)
                            break
                        except queue.Empty:
                            if time.monotonic() >= deadline:
                                raise RuntimeError('Strata engine timed out waiting for output')
                    if line is None:
                        raise RuntimeError(f'Strata engine exited unexpectedly (code {worker.poll()})')
                    print(line, file=trace, flush=True)
                    if line.startswith('ERR '):
                        raise RuntimeError(line)
                    return line

                def send(line):
                    worker.stdin.write(line + '\n')
                    worker.stdin.flush()

                def call_bgen(token_ids, limit):
                    send('BCO 0 ' + str(token_ids[0]))
                    if not read_line().startswith('BCOK '):
                        raise RuntimeError('Strata BCO slot reset failed')
                    t0 = time.monotonic()
                    send(f'BGEN 0 {limit} slot_read=1 temperature=0 top_k=1 seed=42 '
                         + ','.join(map(str, token_ids)))
                    generated, first = [], None
                    while not (line := read_line()).startswith('BDONE '):
                        fields = line.split()
                        if fields[0] in ('BT', 'T'):
                            if first is None:
                                first = time.monotonic() - t0
                            generated.append(int(fields[2 if fields[0] == 'BT' else 1]))
                    fields = line.split()
                    out_n = int(fields[2])
                    reason = fields[3]
                    dec_ms = float(fields[4])
                    pre_ms = float(next(x[5:] for x in fields if x.startswith('read=')))
                    if out_n != len(generated) or reason not in ('length', 'stop'):
                        raise RuntimeError(f'Invalid Strata BDONE: {line}')
                    prompt_tps = 1000.0 * len(token_ids) / pre_ms if pre_ms > 0 else 0.0
                    pred_tps = 1000.0 * max(1, out_n - 1) / dec_ms if dec_ms > 0 and out_n > 1 else 0.0
                    return {
                        'ttft_s': first,
                        'text': tok.decode(generated),
                        'tokens': generated,
                        'timings': {
                            'prompt_n': len(token_ids),
                            'cache_n': 0,
                            'prompt_ms': pre_ms,
                            'prompt_per_second': prompt_tps,
                            'predicted_n': out_n,
                            'predicted_ms': dec_ms,
                            'predicted_per_second': pred_tps,
                        },
                        'done': line,
                    }

                try:
                    while not (ready := read_line()).startswith('READY '):
                        pass
                    startup_s = time.monotonic() - t_boot
                    if ready.split()[1] != str(ctx):
                        raise RuntimeError(f'Strata context {ready} != requested {ctx}')

                    # Warmup
                    call_bgen(warmup_ids, 16)
                    call_bgen(short_ids, 8)
                    short_samples = [call_bgen(short_ids, 8) for _ in range(6)]
                    decode_samples = [call_bgen(p, decode_tokens) for p in panel_ids]

                    prefills = {}
                    for length in prefill_lengths:
                        prompt_ids = exact_prompt_ids(length)
                        reps = 1 if length > 65536 else (2 if length >= 32768 else 3)
                        if length < 32768:
                            call_bgen(prompt_ids, 1)
                        probes = [call_bgen(prompt_ids, context_decode_tokens) for _ in range(reps)]
                        summary_timings = {
                            'prompt_per_second': statistics.median(r['timings']['prompt_per_second'] for r in probes),
                        }
                        dec_rates = [r['timings']['predicted_per_second'] for r in probes
                                     if r['timings']['predicted_n'] > 1 and r['timings']['predicted_per_second'] > 0]
                        if dec_rates:
                            summary_timings['predicted_per_second'] = statistics.median(dec_rates)
                        prefills[str(length)] = {'samples': probes, 'timings': summary_timings}

                    retrieval = []
                    if run_retrieval:
                        for target, code in ((ctx // 2, '63129'), (ctx - 512, '73164')):
                            r_ids = exact_prompt_ids(target, code=code)
                            row = call_bgen(r_ids, 96)
                            channels = InklingDialect().feed_channels(row['text'], final=True)
                            visible = ''.join(text for kind, text in channels if kind == 'content')
                            retrieval.append({
                                'input_tokens': target,
                                'expected_codes': [code],
                                'observed_codes': [visible.strip()],
                                'passed': code in visible.strip(),
                            })
                finally:
                    if worker.poll() is None:
                        try:
                            send('BSTOP 0')
                            send('QUIT')
                        except BrokenPipeError:
                            pass
                        try:
                            worker.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            worker.kill()
                            worker.wait(timeout=15)
        finally:
            sampler.terminate()
            try:
                sampler.wait(timeout=15)
            except subprocess.TimeoutExpired:
                sampler.kill()

    return {
        'config': label, 'label': label, 'started_at': started, 'startup_s': startup_s,
        'c1_decode': statistics.median(r['timings']['predicted_per_second'] for r in decode_samples),
        'samples': decode_samples, 'short_samples': short_samples,
        'ttft_short_s': statistics.median(r['ttft_s'] for r in short_samples),
        'prefills': prefills,
        'retrieval': retrieval,
        'memory': {'gpu_peak_used_mib': round(peak_mib, 2), 'full_benchmark_headroom_passed': headroom_ok},
        'ok': True,
    }


def run(job, output):
    if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
        raise RuntimeError('Strata comparisons require a GPU lease (AUTOBENCH_LEASE)')
    staging = json.loads((output / 'strata-staging.json').read_text())
    profile = job['profile']
    ctx = int(profile.get('context_size', 131072))
    prefill_lengths = tuple(int(n) for n in profile.get(
        'prefill_lengths', [4096, 8192, 16384, 32768, 65536, 130048]))
    decode_tokens = int(profile.get('decode_tokens', 128))
    context_decode_tokens = int(profile.get('context_decode_tokens', 64))
    extra_args = list(profile.get('engine_flags', ['--chunk', '16']))
    same_build = bool(staging['same_release'])
    tok, template, InklingDialect = load_tokenizer(profile)

    lease_managed = os.environ.get('AUTOBENCH_LEASE') in ('labflow', 'local') or bool(os.environ.get('LABFLOW_JOB'))
    running = False
    if (not lease_managed) and ROUTER:
        running = subprocess.check_output(
            ['docker', 'inspect', '--format', '{{.State.Running}}', ROUTER], text=True, timeout=30
        ).strip() == 'true'
    previous_sigterm = signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))
    try:
        if running:
            subprocess.run(['docker', 'stop', '-t', '120', ROUTER], check=True, timeout=140)

        # Symmetric speed arms first: no retrieval during speed timing.
        arms = [
            ('control-before', staging['baseline_exe']),
            ('candidate', staging['candidate_exe']),
            ('control-after', staging['baseline_exe']),
        ]
        rows = []
        for label, exe_path in arms:
            row = measure_arm(
                Path(exe_path), Path(staging['model']), tok, template, InklingDialect,
                label=label, ctx=ctx, prefill_lengths=prefill_lengths,
                decode_tokens=decode_tokens, context_decode_tokens=context_decode_tokens,
                run_retrieval=False, arm_dir=output / label, extra_args=extra_args,
            )
            rows.append(row)
            with (output / 'ledger.jsonl').open('a') as ledger:
                ledger.write(json.dumps(row) + '\n')
            write(output / 'progress.json', {'stage': 'screening', 'last': label, 'completed_runs': len(rows)})

        # Run retrieval after all speed arms complete.
        quality = {}
        for role, exe_path in [('baseline', staging['baseline_exe']), *([] if same_build else [('candidate', staging['candidate_exe'])])]:
            q_row = measure_arm(
                Path(exe_path), Path(staging['model']), tok, template, InklingDialect,
                label=f'quality-{role}', ctx=ctx, prefill_lengths=[],
                decode_tokens=16, context_decode_tokens=1,
                run_retrieval=True, arm_dir=output / f'quality-{role}', extra_args=extra_args,
            )
            quality[role] = {'status': 'not_measured', 'retrieval': q_row['retrieval']}
        before, candidate, after = rows
        write(output / 'quality.json', quality)

        measured = [
            ('Decode (tok/s)', lambda row: row['c1_decode']),
            ('TTFT (s)', lambda row: row['ttft_short_s']),
            ('Startup (s)', lambda row: row['startup_s']),
            ('GPU peak (MiB)', lambda row: row['memory']['gpu_peak_used_mib']),
            *[(f'{length // 1024}K prefill (tok/s)',
               lambda row, k=str(length): row['prefills'][k]['timings']['prompt_per_second'])
              for length in prefill_lengths],
            *[(f'{length // 1024}K decode (tok/s)',
               lambda row, k=str(length): row['prefills'][k]['timings']['predicted_per_second'])
              for length in prefill_lengths
              if all('predicted_per_second' in r['prefills'][str(length)]['timings'] for r in rows)],
        ]
        metrics = {
            name: {'baseline': round((fn(before) + fn(after)) / 2, 3), 'matched': round(fn(candidate), 3)}
            for name, fn in measured
        }
        verdict, reason, verdict_details = judge_gguf_screen(
            before, candidate, after, prefill_lengths,
            same_build=same_build, quality=quality, context_size=ctx,
        )
        write(output / 'result.json', {
            'verdict': verdict,
            'metrics': metrics,
            'quality': quality,
            'reason': reason,
            'verdict_details': verdict_details,
            'attempts': [label for label, _ in arms],
        })
    finally:
        try:
            if running:
                subprocess.run(['docker', 'start', ROUTER], timeout=60, check=False)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == '__main__':
    action, job_path, run_path = sys.argv[1:]
    {'prepare': prepare, 'run': run}[action](json.loads(Path(job_path).read_text()), Path(run_path))
