#!/usr/bin/env python3
"""Docker-free cross-platform llama-server A/B adapter (Linux, WSL, macOS Metal, Windows)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import signal
import subprocess
import sys
import time
from typing import Any
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autobench_stats import reps_for_length
from harness.bench_prompts import document as make_doc
from harness.contention import ArmMonitor, device_memory, estimate_kv_bytes, preflight_vram_check
from harness.gguf_info import inventory
from harness.native_build import file_sha, prepare_native
from harness.screen import schedule, summarize, timing_samples
from harness.effective_config import explicit_perf_flags, parse_effective_config


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def _api(base: str, path: str, payload: Any = None, *, timeout: float = 30.0) -> Any:
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base + path, data=data, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _stream_completion(base: str, prompt: Any, n_predict: int, *, ignore_eos: bool = True, timeout: float = 1800.0) -> dict[str, Any]:
    payload = {
        'prompt': prompt,
        'n_predict': n_predict,
        'temperature': 0,
        'seed': 42,
        'stream': True,
        'cache_prompt': False,
        'ignore_eos': ignore_eos,
        'return_tokens': True,
    }
    req = Request(base + '/completion', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.monotonic()
    first_t: float | None = None
    token_times: list[float] = []
    final: dict[str, Any] = {}
    chunks = []
    with urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            if not raw_line.startswith(b'data:'):
                continue
            event = json.loads(raw_line[5:])
            if event.get('error'):
                raise RuntimeError(str(event['error']))
            now_t = time.monotonic() - t0
            if event.get('tokens') or event.get('content'):
                if first_t is None:
                    first_t = now_t
                token_times.append(now_t)
                chunks.append(event.get('content') or '')
            if event.get('stop'):
                final = event
    timings = final.get('timings') or {}
    itls = sorted(b - a for a, b in zip(token_times, token_times[1:]) if b >= a)
    itl_p50 = itls[len(itls) // 2] if itls else None
    itl_p95 = itls[int(0.95 * (len(itls) - 1))] if itls else None
    return {
        'timings': timings,
        'output_sha256': hashlib.sha256(''.join(chunks).encode()).hexdigest() if any(chunks) else None,
        'ttft_s': first_t,
        'itl_p50_s': itl_p50,
        'itl_p95_s': itl_p95,
    }


def _exact_tokens(base: str, target_len: int) -> list[int]:
    est = target_len
    for _ in range(5):
        text, _ = make_doc(est, seed=target_len)
        toks = _api(base, '/tokenize', {'content': text, 'add_special': True}, timeout=60.0)['tokens']
        if len(toks) >= target_len:
            return list(toks[:target_len])
        est = int(est * target_len / max(1, len(toks))) + 64
    raise RuntimeError(f'Unable to construct exact {target_len}-token prompt')


def run(job: dict[str, Any], out_dir: Path) -> None:
    if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
        raise RuntimeError('A GPU lease is required (set AUTOBENCH_LEASE via autobench or run under labflow)')
    profile = job.get('profile') or {}
    base_bin = profile.get('baseline_bin')
    cand_bin = profile.get('candidate_bin')
    if not base_bin or not cand_bin:
        raise RuntimeError('native-llama adapter requires profile.baseline_bin (and candidate_bin)')
    model_path = job.get('model_path') or profile.get('fixture')
    if not model_path or not Path(model_path).is_file():
        raise RuntimeError(f'Model GGUF not found: {model_path}')

    ctx = int(profile.get('context_size', 131072))
    gpu_layers = str(profile.get('gpu_layers', 99))
    prefill_lengths = [int(x) for x in (profile.get('prefill_lengths') or [4096, 32768])]
    decode_tokens = int(profile.get('context_decode_tokens', 128))
    soak_s = float(profile.get('soak_s', 0))
    design = schedule(profile)
    if any(n < 1 or n + decode_tokens > ctx for n in prefill_lengths):
        raise ValueError('Input plus generated tokens exceeds allocated context')
    provenance = out_dir / 'build-provenance.json'
    revisions = (profile['baseline']['revision'], job['release']['revision'])
    if not provenance.exists():
        prepare_native(out_dir, job['source'], revisions, (base_bin, cand_bin), profile.get('backend'))
    arms = json.loads(provenance.read_text())['arms']
    if tuple(arms[role]['commit_sha'] for role in ('baseline', 'candidate')) != revisions:
        raise ValueError('Build provenance does not match job revisions')
    hashes = {role: file_sha(path) for role, path in [('baseline', base_bin), ('candidate', cand_bin)]}
    same = job['release']['revision'] == profile['baseline']['revision']
    if same != (hashes['candidate'] == hashes['baseline']):
        raise ValueError('Binary identity does not match A/A or A/B design')
    preflight = {'decision': 'unavailable', 'reason': 'VRAM telemetry unavailable'}
    memory = device_memory()
    if memory.get('vram_total_mib') and int(gpu_layers) > 0:
        kv = estimate_kv_bytes(inventory(model_path), ctx)
        preflight = preflight_vram_check(vram_total_mib=memory['vram_total_mib'],
            vram_free_mib=memory['vram_free_mib'], model_bytes=Path(model_path).stat().st_size,
            kv_bytes=kv)
        if preflight['decision'] == 'refuse':
            (out_dir / 'preflight.json').write_text(json.dumps(preflight))
            raise RuntimeError(preflight['reason'])

    common_flags = [
        '--model', str(model_path),
        '--ctx-size', str(ctx),
        '--parallel', '1',
        '--n-gpu-layers', gpu_layers,
        '--host', '127.0.0.1',
        *explicit_perf_flags(profile),
        *(str(f) for f in (profile.get('default_engine_flags') or [])),
        *(str(f) for f in (profile.get('engine_flags') or [])),
    ]

    samples: list[dict[str, Any]] = []
    configs, reports = [], []
    prompt_cache: dict[int, list[int]] = {}
    outputs = {'baseline': {}, 'candidate': {}}
    sentinel_drifts: list[dict[str, Any]] = []

    for item in design['schedule']:
        arm = item['arm']
        launch = item['launch']
        binary = base_bin if arm == 'baseline' else cand_bin
        port = int(profile.get('server_port') or _free_port())
        base_url = f'http://127.0.0.1:{port}'
        cmd = [str(binary), *common_flags, '--port', str(port)]
        log_path = out_dir / f'launch-{launch:02d}-{arm}.log'
        if file_sha(binary) != arms[arm]['binary_sha256']:
            raise RuntimeError(f'{arm} executable changed after identification')
        with ArmMonitor() as monitor, log_path.open('w') as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            try:
                # Wait for /health
                deadline = time.monotonic() + float(profile.get('startup_timeout_seconds', 180))
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f'{arm} llama-server exited early (rc={proc.returncode}); see {log_path}')
                    try:
                        if _api(base_url, '/health', timeout=2.0).get('status') == 'ok':
                            break
                    except Exception:
                        pass
                    if time.monotonic() > deadline:
                        raise RuntimeError(f'{arm} llama-server readiness timeout')
                    time.sleep(0.25)

                if soak_s > 0:
                    time.sleep(soak_s)

                props = {}
                try:
                    props = _api(base_url, '/props', timeout=10.0)
                except Exception:
                    pass
                log_fh.flush()
                startup_log = log_path.read_text(errors='replace')
                eff = parse_effective_config(props, startup_log, requested_args=cmd[1:])
                if eff.get('n_ctx') != ctx:
                    raise RuntimeError(f'Could not confirm requested context {ctx} on {arm}')
                configs.append((arm, eff))

                # Prepare exact token prompts once
                for length in prefill_lengths:
                    if length not in prompt_cache:
                        prompt_cache[length] = _exact_tokens(base_url, length)

                sent_start = _stream_completion(base_url, prompt_cache[prefill_lengths[0]][:128], 64, ignore_eos=True)
                s0 = float((sent_start['timings'] or {}).get('predicted_per_second') or 0.0)

                for length in prefill_lengths:
                    toks = prompt_cache[length]
                    warmups, reps = reps_for_length(length)
                    if fixed := profile.get('prefill_repeats'):
                        reps = max(2, int(fixed))
                    for _ in range(warmups):
                        _stream_completion(base_url, toks, 1, ignore_eos=True)
                    for rep in range(1, reps + 1):
                        t_s = time.time()
                        probe = _stream_completion(base_url, toks, decode_tokens, ignore_eos=True)
                        t_e = time.time()
                        if profile.get('check_output'):
                            outputs[arm].setdefault(length, []).append(probe['output_sha256'])
                        timings = probe['timings']
                        if not timings.get('prompt_per_second') or not timings.get('predicted_per_second'):
                            raise RuntimeError('Incomplete server throughput timings')
                        if timings.get('predicted_n') != decode_tokens:
                            raise RuntimeError('Incomplete decode timing')
                        samples.extend(dict(s, t_start=t_s, t_end=t_e)
                                       for s in timing_samples(item, length, rep, probe))

                sent_end = _stream_completion(base_url, prompt_cache[prefill_lengths[0]][:128], 64, ignore_eos=True)
                s1 = float((sent_end['timings'] or {}).get('predicted_per_second') or 0.0)
                if not s0 or not s1:
                    raise RuntimeError('Missing sentinel timing')
                drift = abs(s1 - s0) / max(s0, 1e-9) * 100.0 if s0 > 0 else 0.0
                sentinel_drifts.append({'launch': launch, 'arm': arm, 'sentinel_drift_pct': round(drift, 3)})
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
        reports.append(monitor.report(item, drift))

    result = summarize(design, samples, reports, configs)
    if profile.get('check_output'):
        # A non-deterministic baseline cannot establish an exact-match expectation.
        stable = all(None not in values and len(set(values)) == 1 for values in outputs['baseline'].values())
        quality = {}
        for role, by_length in outputs.items():
            matches = sum(x == outputs['baseline'][n][0] for n, values in by_length.items() for x in values)
            total = sum(map(len, by_length.values()))
            quality[role] = dict(check='exact streamed text', passed=matches, scored=total) if stable else {
                'status': 'unavailable', 'reason': 'Missing or unstable baseline output'}
        result.update(quality=quality, output_hashes=outputs)
    result['prompt_sha256'] = hashlib.sha256(json.dumps(prompt_cache, sort_keys=True).encode()).hexdigest()
    result['config']['requested_args'] = common_flags
    result.update(sentinel_drifts=sentinel_drifts, preflight=preflight, same_build=same,
                  binary_hashes=hashes)
    if preflight['decision'] == 'unavailable':
        result['contention']['warnings'].append(preflight['reason'])

    (out_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    job_path, out_path = map(Path, sys.argv[1:3])
    run(json.loads(job_path.read_text()), out_path)
