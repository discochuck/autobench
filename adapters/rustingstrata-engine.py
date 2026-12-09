"""Stage and benchmark two RustingStrata releases via ROCm HIP across 4K-128K context."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from autobench import SHA, write
from benchmark_workloads import judge_gguf_screen
from harness import bench_prompts, rocm_gguf

REPO = 'RustingStudio/RustingStrata'
ASSET = 'rustingstrata-linux-x86_64'
ROUTER = os.environ.get('AUTOBENCH_ROUTER_CONTAINER', '')


def checked_file(path, expected):
    with Path(path).open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'Checksum mismatch for {Path(path).name}: {actual} != {expected}')


def resolve_release_asset(tag):
    """Fetch official download URL and SHA-256 for rustingstrata-linux-x86_64."""
    url = f'https://github.com/{REPO}/releases/download/{tag}/{ASSET}'
    try:
        req = Request(f'https://api.github.com/repos/{REPO}/releases/tags/{tag}',
                      headers={'User-Agent': 'autobench/1', 'Accept': 'application/json'})
        if token := os.environ.get('GH_TOKEN'):
            req.add_header('Authorization', 'Bearer ' + token)
        with urlopen(req, timeout=20) as resp:
            data = json.load(resp)
        for asset in data.get('assets', []):
            if asset.get('name') == ASSET:
                digest = (asset.get('digest') or '').removeprefix('sha256:')
                if re.fullmatch(r'[a-f0-9]{64}', digest):
                    return asset['browser_download_url'], digest
    except OSError:
        pass
    # Fallback to GitHub expanded_assets HTML if API is rate-limited
    with urlopen(f'https://github.com/{REPO}/releases/expanded_assets/{tag}', timeout=20) as resp:
        html = resp.read(2**20).decode(errors='replace')
    match = re.search(
        r'aria-label="Copy to clipboard digest for ' + re.escape(ASSET) + r'"[^>]*value="sha256:([a-f0-9]{64})"',
        html,
    )
    if not match:
        raise ValueError(f'SHA-256 digest unavailable for {REPO} {tag} {ASSET}')
    return url, match.group(1)


def stage_binary(cache_dir, tag, expected_sha=None):
    if expected_sha and re.fullmatch(r'[a-f0-9]{64}', expected_sha):
        url = f'https://github.com/{REPO}/releases/download/{tag}/{ASSET}'
        sha = expected_sha
    else:
        url, sha = resolve_release_asset(tag)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f'rustingstrata-{sha[:16]}.bin'
    if target.is_file():
        try:
            checked_file(target, sha)
            target.chmod(0o755)
            return target, sha, url
        except ValueError:
            target.unlink(missing_ok=True)
    part = target.with_suffix('.part')
    try:
        subprocess.run(
            ['curl', '--fail', '--silent', '--show-error', '--location',
             '--max-time', '240', '--max-filesize', '200000000',
             '--output', str(part), url],
            check=True,
        )
        checked_file(part, sha)
        part.chmod(0o755)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target, sha, url


def prepare(job, output):
    profile = job['profile']
    pin = profile['baseline']
    release = job['release']
    revision = release['revision']
    tag = release['label']
    if not SHA.fullmatch(revision):
        raise ValueError('Candidate RustingStrata revision must be pinned')

    model = Path(profile['fixture']).resolve(strict=True)
    checked_file(model, pin['model_sha256'])

    cache_dir = output.parents[2] / 'artifacts'
    baseline_bin, baseline_sha, baseline_url = stage_binary(
        cache_dir, pin['tag'], expected_sha=pin.get('binary_sha256'),
    )
    same_release = revision == pin['revision']
    if same_release:
        candidate_bin, candidate_sha, candidate_url = baseline_bin, baseline_sha, baseline_url
    else:
        candidate_bin, candidate_sha, candidate_url = stage_binary(cache_dir, tag)

    write(output / 'rustingstrata-staging.json', {
        'baseline_bin': str(baseline_bin),
        'baseline_sha256': baseline_sha,
        'baseline_url': baseline_url,
        'candidate_bin': str(candidate_bin),
        'candidate_sha256': candidate_sha,
        'candidate_url': candidate_url,
        'model': str(model),
        'same_release': same_release,
    })


def http_json(base, path, body=None, timeout=60):
    req = Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'},
    )
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def stream_chat(base, model_id, prompt_text, max_tokens, watch):
    watch.check()
    payload = {
        'model': model_id,
        'messages': [{'role': 'user', 'content': prompt_text}],
        'max_tokens': max_tokens,
        'temperature': 0,
        'top_k': 1,
        'seed': 42,
        'stream': True,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': False},
    }
    req = Request(base + '/v1/chat/completions', data=json.dumps(payload).encode(),
                  headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    first = None
    pieces = []
    usage = {}
    timings = {}
    with urlopen(req, timeout=1800) as resp:
        with watch.lock:
            watch.responses.add(resp)
        try:
            for raw in resp:
                watch.check()
                if not raw.startswith(b'data:'):
                    continue
                chunk = raw[5:].strip()
                if chunk == b'[DONE]' or not chunk:
                    continue
                ev = json.loads(chunk)
                if ev.get('error'):
                    raise RuntimeError(str(ev['error']))
                if ev.get('usage'):
                    usage = ev['usage']
                if ev.get('timings'):
                    timings = ev['timings']
                for choice in ev.get('choices') or []:
                    delta = choice.get('delta') or {}
                    text = (delta.get('content') or '') + (delta.get('reasoning_content') or '')
                    if text:
                        if first is None:
                            first = time.monotonic() - start
                        pieces.append(text)
        finally:
            with watch.lock:
                watch.responses.discard(resp)
    watch.check()
    wall = time.monotonic() - start
    if first is None:
        first = wall
    prompt_n = timings.get('prompt_n') or usage.get('prompt_tokens') or 0
    cached_n = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or timings.get('cache_n', 0)
    pred_n = timings.get('predicted_n') or usage.get('completion_tokens') or 0
    prompt_ms = timings.get('prompt_ms') or (first * 1000.0)
    pred_ms = timings.get('predicted_ms') or max(1.0, (wall - first) * 1000.0)
    prompt_tps = timings.get('prompt_per_second') or (1000.0 * prompt_n / prompt_ms if prompt_ms > 0 else 0.0)
    pred_tps = timings.get('predicted_per_second') or (
        1000.0 * max(1, pred_n - 1) / pred_ms if pred_n > 1 and pred_ms > 0 else 0.0
    )
    if not prompt_n or not pred_n:
        raise RuntimeError(f'RustingStrata response missing token counts: usage={usage} timings={timings}')
    return {
        'text': ''.join(pieces),
        'ttft_s': first,
        'wall_s': wall,
        'timings': {
            'prompt_n': int(prompt_n),
            'cache_n': int(cached_n),
            'prompt_ms': float(prompt_ms),
            'prompt_per_second': float(prompt_tps),
            'predicted_n': int(pred_n),
            'predicted_ms': float(pred_ms),
            'predicted_per_second': float(pred_tps),
        },
    }


def build_exact_prompt(base, target_tokens, *, seed, code=None):
    """Build a unique prompt that tokenizes near target_tokens (<= target_tokens)."""
    estimate = target_tokens
    prompt = ''
    codes = []
    for _ in range(6):
        if code is not None:
            prompt, codes = bench_prompts.document(estimate, seed=seed, needles=3)
        else:
            prompt, _ = bench_prompts.document(estimate, seed=seed, needles=1)
        toks = http_json(base, '/tokenize', {'content': prompt, 'add_special': False, 'parse_special': True},
                         timeout=60)['tokens']
        if abs(len(toks) - target_tokens) <= max(64, int(target_tokens * 0.015)):
            return prompt, codes, len(toks)
        estimate = max(100, int(estimate * target_tokens / max(1, len(toks))))
    return prompt, codes, len(toks)


def run(job, output):
    if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
        raise RuntimeError('RustingStrata comparisons require a GPU lease (AUTOBENCH_LEASE)')
    staging = json.loads((output / 'rustingstrata-staging.json').read_text())
    profile = job['profile']
    image = profile['image']
    ctx = int(profile.get('context_size', 131072))
    prefill_lengths = tuple(int(n) for n in profile.get(
        'prefill_lengths', [4096, 8192, 16384, 32768, 65536, 130048]))
    decode_tokens = int(profile.get('decode_tokens', 128))
    context_decode_tokens = int(profile.get('context_decode_tokens', 64))
    extra_flags = list(profile.get('default_engine_flags', [])) + list(profile.get('engine_flags', []))
    same_build = bool(staging['same_release'])
    cache_dir = output.parents[2] / 'artifacts' / 'rustingstrata-cache'
    cache_dir.mkdir(parents=True, exist_ok=True)

    run_id = hashlib.sha256(os.fsencode(output.resolve())).hexdigest()[:12]
    sensor_name = f'autobench-rs-sensor-{run_id}'
    cand_name = f'autobench-rs-cand-{run_id}'
    base_url = 'http://127.0.0.1:8082'
    shutil.copyfile(HERE.parent / 'harness' / 'memprobe.py', output / 'memprobe.py')
    rocm_gguf.configure(root=output, model_root=output.parent, ctx=ctx, aux=sensor_name, candidate=cand_name)

    lease_managed = os.environ.get('AUTOBENCH_LEASE') in ('labflow', 'local') or bool(os.environ.get('LABFLOW_JOB'))
    restore_router = False
    if (not lease_managed) and ROUTER:
        restore_router = subprocess.check_output(
            ['docker', 'inspect', '--format', '{{.State.Running}}', ROUTER], text=True, timeout=30
        ).strip() == 'true'
    previous_sigterm = signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))

    probe_proc = None
    watch = None

    def stop_cand():
        if subprocess.run(['docker', 'inspect', cand_name], capture_output=True).returncode == 0:
            subprocess.run(['docker', 'rm', '-f', cand_name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)

    def start_sensor():
        nonlocal probe_proc, watch
        subprocess.run(['docker', 'rm', '-f', sensor_name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)
        label_args = ['--label', 'labflow.job=' + os.environ['LABFLOW_JOB']] if os.environ.get('LABFLOW_JOB') else []
        rocm_gguf.command(
            'docker', 'run', '--pull', 'never', '-d', '--name', sensor_name,
            '--network', 'none', '--memory', '2g', '--device', '/dev/dxg',
            *label_args,
            '-e', 'HSA_ENABLE_DXG_DETECTION=1',
            '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
            '-v', f'{output}:/models/{output.name}:ro',
            '--entrypoint', '/bin/sleep', image, '86400',
        )
        probe_proc = subprocess.Popen(
            ['docker', 'exec', sensor_name, 'python3', '-u', f'/models/{output.name}/memprobe.py'],
            stdout=subprocess.PIPE, stderr=(output / 'sensor.stderr').open('w'), text=True,
        )
        watch = rocm_gguf.Watch(probe_proc)
        deadline = time.monotonic() + 20
        while watch.last is None and time.monotonic() < deadline:
            time.sleep(0.2)
        watch.check()

    def measure_arm(label, binary_path, do_retrieval):
        stop_cand()
        arm_dir = output / label
        arm_dir.mkdir(parents=True, exist_ok=True)
        memory_start = len(watch.samples)
        started = time.time()
        t_boot = time.monotonic()
        label_args = ['--label', 'labflow.job=' + os.environ['LABFLOW_JOB']] if os.environ.get('LABFLOW_JOB') else []
        cmd = [
            'docker', 'run', '--pull', 'never', '-d', '--name', cand_name,
            '--memory', '19g', '--memory-swap', '19g', '--device', '/dev/dxg',
            *label_args,
            '-e', 'HSA_ENABLE_DXG_DETECTION=1',
            '-e', 'LD_LIBRARY_PATH=/opt/rocm/lib',
            '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
            '-v', f'{binary_path}:/usr/local/bin/rustingstrata:ro',
            '-v', f'{staging["model"]}:/weights/model.gguf:ro',
            '-v', f'{cache_dir}:/root/.cache/rusting_strata',
            '-p', '127.0.0.1:8082:8080',
            '--entrypoint', '/usr/local/bin/rustingstrata',
            image,
            'serve', '--model', '/weights/model.gguf', '--gpu', '--backend', 'hip',
            '--ctx', str(ctx), '--addr', '0.0.0.0:8080', '--no-webui',
            '--think', 'false', '--cache-ram', '0', '--alias', 'bench-model',
            *extra_flags,
        ]
        rocm_gguf.command(*cmd)
        try:
            deadline = time.monotonic() + 420
            while True:
                watch.check()
                try:
                    models = http_json(base_url, '/v1/models', timeout=5).get('data') or []
                    if models:
                        model_id = models[0]['id']
                        break
                except OSError:
                    pass
                state = rocm_gguf.command('docker', 'inspect', cand_name, '--format', '{{.State.Running}}').strip()
                if state != 'true':
                    logs = subprocess.run(['docker', 'logs', cand_name], capture_output=True, text=True).stdout
                    raise RuntimeError('RustingStrata exited during startup: ' + logs[-2000:])
                if time.monotonic() > deadline:
                    raise RuntimeError('RustingStrata startup timeout')
                time.sleep(1)
            startup_s = time.monotonic() - t_boot

            # Warmup + short TTFT + decode panel
            stream_chat(base_url, model_id, 'Reply with the single word: ready', 16, watch)
            short_samples = [
                stream_chat(base_url, model_id, f'[{i}] Reply with the single word: ready', 8, watch)
                for i in range(6)
            ]
            decode_samples = [
                stream_chat(base_url, model_id, f'[panel {idx}] {p}', decode_tokens, watch)
                for idx, p in enumerate(bench_prompts.PROMPTS[:4], 1)
            ]

            prefills = {}
            for length in prefill_lengths:
                reps = 1 if length > 65536 else (2 if length >= 32768 else 3)
                if length < 32768:
                    warm_prompt, _, _ = build_exact_prompt(base_url, length, seed=length + 1000)
                    stream_chat(base_url, model_id, warm_prompt, 4, watch)
                probes = []
                for rep in range(reps):
                    prompt_text, _, _ = build_exact_prompt(base_url, length, seed=length + rep + 1)
                    row = stream_chat(base_url, model_id, prompt_text, context_decode_tokens, watch)
                    if row['timings']['cache_n'] != 0:
                        raise RuntimeError(f'Unexpected prompt cache reuse in {length}-token probe')
                    # Normalize prompt_n label bucket to target length for cross-arm alignment
                    probes.append(row)
                summary_timings = {
                    'prompt_per_second': statistics.median(r['timings']['prompt_per_second'] for r in probes),
                }
                dec_rates = [r['timings']['predicted_per_second'] for r in probes
                             if r['timings']['predicted_n'] > 1 and r['timings']['predicted_per_second'] > 0]
                if dec_rates:
                    summary_timings['predicted_per_second'] = statistics.median(dec_rates)
                prefills[str(length)] = {'samples': probes, 'timings': summary_timings}

            retrieval = []
            if do_retrieval:
                for target in (ctx // 2, int(ctx * 0.96)):
                    r_prompt, expected, actual_toks = build_exact_prompt(
                        base_url, target, seed=target, code=True)
                    row = stream_chat(base_url, model_id, r_prompt, 128, watch)
                    observed = re.findall(r'\b[A-Z0-9]{8}\b', row['text'])
                    retrieval.append({
                        'input_tokens': actual_toks,
                        'expected_codes': expected,
                        'observed_codes': observed,
                        'passed': observed == expected,
                    })

            mem = watch.summary(memory_start)
        finally:
            logs = subprocess.run(['docker', 'logs', cand_name], capture_output=True, text=True)
            (arm_dir / 'engine.log').write_text(logs.stdout + logs.stderr)
            stop_cand()

        return {
            'config': label, 'label': label, 'started_at': started, 'startup_s': startup_s,
            'c1_decode': statistics.median(r['timings']['predicted_per_second'] for r in decode_samples),
            'samples': decode_samples, 'short_samples': short_samples,
            'ttft_short_s': statistics.median(r['ttft_s'] for r in short_samples),
            'prefills': prefills,
            'retrieval': retrieval,
            'memory': mem,
            'ok': True,
        }

    try:
        if restore_router:
            subprocess.run(['docker', 'stop', '-t', '120', ROUTER], check=True, timeout=140)
        start_sensor()

        # Symmetric speed arms first: retrieval runs after all speed arms complete.
        arms = [
            ('control-before', staging['baseline_bin']),
            ('candidate', staging['candidate_bin']),
            ('control-after', staging['baseline_bin']),
        ]
        rows = []
        for label, binary in arms:
            row = measure_arm(label, Path(binary), False)
            rows.append(row)
            with (output / 'ledger.jsonl').open('a') as ledger:
                ledger.write(json.dumps(row) + '\n')
            write(output / 'progress.json', {'stage': 'screening', 'last': label, 'completed_runs': len(rows)})

        before, candidate, after = rows
        quality = {}
        for role, binary in [('baseline', staging['baseline_bin']), *([] if same_build else [('candidate', staging['candidate_bin'])])]:
            q_row = measure_arm(f'quality-{role}', Path(binary), True)
            quality[role] = {'status': 'not_measured', 'retrieval': q_row['retrieval']}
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
        stop_cand()
        if watch:
            watch.done.set()
        if probe_proc:
            probe_proc.terminate()
            try:
                probe_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                probe_proc.kill()
        subprocess.run(['docker', 'rm', '-f', sensor_name], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)
        try:
            if restore_router:
                subprocess.run(['docker', 'start', ROUTER], timeout=60, check=False)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == '__main__':
    action, job_path, run_path = sys.argv[1:]
    {'prepare': prepare, 'run': run}[action](json.loads(Path(job_path).read_text()), Path(run_path))
