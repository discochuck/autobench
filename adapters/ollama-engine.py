#!/usr/bin/env python3
"""Stage and benchmark Ollama releases across 4K-128K context on a pinned GGUF.

On WSL2 with AMD GPUs, stock Linux `ollama/ollama:rocm` segfaults in `/dev/dxg`
GPU discovery and falls back to CPU. This adapter automatically stages the
official Windows native `ollama-windows-amd64.zip` + `ollama-windows-amd64-rocm.zip`
release binaries on WSL2 and runs `ollama.exe serve` directly on the Windows
ROCm/HIP driver inside a dedicated Windows Job Object.
On native Linux hosts, it uses Docker (`ollama/ollama:rocm`).
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from autobench import write
from benchmark_workloads import judge_gguf_screen
from autobench_stats import reps_for_suite
from harness import bench_prompts, rocm_gguf
from harness.effective_config import parse_effective_config_with_provenance
from harness.prompt_bank import PromptBank
from harness.screen import measure_screen

ROUTER = os.environ.get('AUTOBENCH_ROUTER_CONTAINER', '')
SENSOR_IMAGE = 'sha256:ae608f9d76101704c6b0f0e5f915c2f3ccacde71feb584e1ead6d3076fcf203c'
PORT = 11439
WIN_CACHE_ROOT = Path('/mnt/c/Users/chuck/ollama-bench')
WIN_CURL = Path('/mnt/c/Windows/System32/curl.exe')
POWERSHELL = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'


class _WindowsMemWatch(rocm_gguf.Watch):
    """Merge Windows WDDM samples with the WSL host memory reading."""
    startup_timeout = 25
    sample_timeout = 15

    def parse_sample(self, line):
        if not line.lstrip().startswith('{'):
            return None
        row = json.loads(line)
        if not 0 <= row['gpu_free'] <= row['gpu_total'] or not row['gpu_total']:
            raise ValueError('Invalid Windows GPU memory sample')
        row['host_available'] = next(
            int(entry.split()[1]) * 1024
            for entry in Path('/proc/meminfo').read_text().splitlines()
            if entry.startswith('MemAvailable:')
        )
        row['time'] = time.time()
        return row


def _start_windows_memprobe(run_dir: Path) -> subprocess.Popen:
    script = r"""
$ErrorActionPreference = 'Stop'
$usage = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory
$cards = foreach ($d in Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\DirectX\*') {
    if ($d.DedicatedVideoMemory -gt 0) {
        $key = 'luid_0x{0:x8}_0x{1:x8}_phys_0' -f ($d.AdapterLuid -shr 32), ($d.AdapterLuid -band 0xffffffffL)
        foreach ($u in $usage) {
            if ($u.Name -eq $key) {
                [pscustomobject]@{total=[int64]$d.DedicatedVideoMemory; id=$key}
            }
        }
    }
}
$card = @($cards | Sort-Object total -Descending)[0]
if ($null -eq $card) { throw 'No active WDDM adapter' }
Get-Counter -Counter "\GPU Adapter Memory($($card.id))\Dedicated Usage" -SampleInterval 1 -Continuous | ForEach-Object {
    $free = [int64]($card.total - [int64]$_.CounterSamples[0].CookedValue)
    if ($free -lt 0) { $free = [int64]0 }
    @{gpu_total=$card.total; gpu_free=$free} | ConvertTo-Json -Compress
}
"""
    encoded = base64.b64encode(script.encode('utf-16le')).decode()
    with (run_dir / 'sensor.stderr').open('w') as stderr:
        return subprocess.Popen(
            [POWERSHELL, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
            stdout=subprocess.PIPE, stderr=stderr, text=True,
        )


def _is_wsl2() -> bool:
    return Path('/dev/dxg').exists() and Path('/mnt/c/Users/chuck').is_dir()


def _watched_command(watch, cmd, *, timeout, data=None, on_poll=None, **kwargs):
    """Interrupt long imports and generations even while waiting for their first byte."""
    watch.check()
    if on_poll is not None:
        on_poll()
    deadline = time.monotonic() + timeout
    with subprocess.Popen(cmd, stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs) as proc:
        try:
            while True:
                watch.check()
                if on_poll is not None:
                    on_poll()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                try:
                    stdout, stderr = proc.communicate(data, timeout=min(0.5, remaining))
                    break
                except subprocess.TimeoutExpired:
                    # communicate retains the unsent input across a timeout.
                    data = None
            watch.check()
            if on_poll is not None:
                on_poll()
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, cmd, stdout, stderr)
            return stdout
        except BaseException:
            proc.kill()
            raise


def _http_json(watch, path: str, payload: dict | None = None, timeout: int = 300, *,
               windows=False, on_poll=None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    cmd = [str(WIN_CURL) if windows else 'curl', '-q', '-fsS', '--noproxy', '*', '--max-time', str(timeout)]
    if data is not None:
        cmd += ['-H', 'Content-Type: application/json', '--data-binary', '@-']
    cmd.append(f'http://127.0.0.1:{PORT}{path}')
    raw = _watched_command(watch, cmd, data=data, timeout=timeout + 15, on_poll=on_poll)
    return json.loads(raw)


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + '.part')
    subprocess.run(['curl', '-fL', '--retry', '3', '-o', str(tmp), url], check=True)
    tmp.replace(dest)


def _stage_windows_release(tag: str) -> Path:
    """Download and cache native Windows ollama.exe + ROCm overlay for `tag`."""
    dest_dir = WIN_CACHE_ROOT / tag
    exe = dest_dir / 'ollama.exe'
    marker = dest_dir / '.rocm_staged'
    if exe.is_file() and marker.is_file():
        return exe

    dest_dir.mkdir(parents=True, exist_ok=True)
    base_url = f'https://github.com/ollama/ollama/releases/download/{tag}'
    for name in ('ollama-windows-amd64.zip', 'ollama-windows-amd64-rocm.zip'):
        zip_path = WIN_CACHE_ROOT / f'{tag}-{name}'
        if not zip_path.is_file():
            print(f'DOWNLOAD {tag} {name}', flush=True)
            _download(f'{base_url}/{name}', zip_path)
        print(f'EXTRACT {tag} {name}', flush=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest_dir)
        zip_path.unlink(missing_ok=True)
    if not exe.is_file():
        raise FileNotFoundError(f'Missing ollama.exe after extracting {tag} into {dest_dir}')
    marker.write_text(f'{tag}\n')
    return exe


def _win_path(p: Path) -> str:
    return subprocess.check_output(['wslpath', '-w', str(p)], text=True).strip()


def prepare(job: dict, run_dir: Path) -> None:
    profile = job['profile']
    fixture = Path(profile['fixture'])
    if not fixture.is_file():
        raise FileNotFoundError(f'Missing GGUF fixture: {fixture}')

    if _is_wsl2():
        base_tag = profile['baseline'].get('tag') or job['release']['label']
        cand_tag = job['release']['label']
        base_exe = _stage_windows_release(base_tag)
        cand_exe = _stage_windows_release(cand_tag)
        write(run_dir / 'ollama-staging.json', {
            'mode': 'windows-rocm',
            'fixture': str(fixture),
            'baseline_tag': base_tag,
            'candidate_tag': cand_tag,
            'baseline_exe': str(base_exe),
            'candidate_exe': str(cand_exe),
        })
        return

    base_img = profile['baseline']['image']
    cand_img = profile.get('image') or 'ollama/ollama:rocm'
    for img in (base_img, cand_img):
        subprocess.run(['docker', 'image', 'inspect', img], check=True, stdout=subprocess.DEVNULL)
    write(run_dir / 'ollama-staging.json', {
        'mode': 'docker-rocm',
        'fixture': str(fixture),
        'baseline_image': base_img,
        'candidate_image': cand_img,
    })


def _windows_env(ctx: int, models_win: str, kv_cache_type: str = 'f16') -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        'OLLAMA_HOST': f'127.0.0.1:{PORT}',
        'OLLAMA_MODELS': models_win,
        'OLLAMA_FLASH_ATTENTION': '1',
        'OLLAMA_KV_CACHE_TYPE': str(kv_cache_type),
        'OLLAMA_CONTEXT_LENGTH': str(ctx),
        'OLLAMA_VULKAN': '0',
        'WSLENV': ':'.join([
            'OLLAMA_HOST', 'OLLAMA_MODELS', 'OLLAMA_FLASH_ATTENTION',
            'OLLAMA_KV_CACHE_TYPE', 'OLLAMA_CONTEXT_LENGTH', 'OLLAMA_VULKAN',
        ]),
    })
    return env


def _start_windows_server(exe, env, log_path):
    script = (HERE / 'ollama-serve.ps1').read_text()
    encoded = base64.b64encode(script.encode('utf-16le')).decode()
    env = dict(env, AUTOBENCH_OLLAMA_EXE=_win_path(exe),
               WSLENV=env['WSLENV'] + ':AUTOBENCH_OLLAMA_EXE')
    with log_path.open('wb') as log:
        return subprocess.Popen(
            [POWERSHELL, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
            cwd=exe.parent, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
        )


def _stop_windows_server(proc):
    # Closing the private pipe tells the Windows supervisor to release its job.
    proc.stdin.close()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _wait_for_gpu_load(watch, start, idle_mib, log_path):
    deadline = time.monotonic() + 5
    while True:
        watch.check()
        if len(watch.samples) > start:
            peak = watch.summary(start)['gpu_peak_used_mib']
            if peak - idle_mib >= 1500:
                return
        if time.monotonic() >= deadline:
            raise RuntimeError(f'No fresh evidence of Ollama GPU load above idle VRAM. Check {log_path}.')
        time.sleep(0.1)


def _measure_arm(staging: dict, target_key: str, fixture: Path, ctx: int, prefill_lengths: list[int],
                 decode_tokens: int, watch: rocm_gguf.Watch, label: str, run_dir: Path,
                 gpu: str | None = None, *, kv_cache_type: str = 'f16',
                 prefill_repeats: int | None = None, prefill_warmups: int = 0,
                 suite_revision: str | None = None, short_decode_tokens: int = 32,
                 use_bench_prompts: bool = False, strict_counts: bool = False,
                 calibrate_lengths: bool = False, prompt_bank_dir: Path | None = None) -> dict:
    mode = staging.get('mode', 'docker-rocm')
    log_path = run_dir / f'server-{label}.log'
    proc = None
    container_id = None

    windows = mode == 'windows-rocm'
    cid_path = None if windows else run_dir / f'ollama-{label}.cid'

    def check_server():
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f'Ollama launcher exited early. Check {log_path}.')

    def request(path, payload=None, timeout=300):
        check_server()
        watch.check()
        response = _http_json(watch, path, payload, timeout, windows=windows,
                              on_poll=check_server if proc is not None else None)
        check_server()
        watch.check()
        return response

    watch.check()
    t0 = time.monotonic()
    try:
        if windows:
            exe = Path(staging[f'{target_key}_exe'])
            models_dir = WIN_CACHE_ROOT / 'models'
            models_dir.mkdir(parents=True, exist_ok=True)
            env = _windows_env(ctx, _win_path(models_dir), kv_cache_type=kv_cache_type)
            proc = _start_windows_server(exe, env, log_path)
        else:
            image = staging[f'{target_key}_image']
            cid_path.unlink(missing_ok=True)
            cmd = [
                'docker', 'run', '-d', '--rm', '--name', f'autobench-ollama-{label}-{os.getpid()}',
                '--cidfile', str(cid_path),
                *rocm_gguf.job_labels(),
                *rocm_gguf.gpu_env_flags(gpu),
                '--device', '/dev/kfd', '--device', '/dev/dri',
                '-p', f'127.0.0.1:{PORT}:11434',
                '-e', 'OLLAMA_FLASH_ATTENTION=1',
                '-e', f'OLLAMA_KV_CACHE_TYPE={kv_cache_type}',
                '-e', f'OLLAMA_CONTEXT_LENGTH={ctx}',
                '-v', f'{fixture.parent}:/weights:ro',
                image,
            ]
            container_id = _watched_command(watch, cmd, timeout=60).decode().strip()
            if not container_id and cid_path.is_file():
                container_id = cid_path.read_text().strip()
            if not container_id:
                raise RuntimeError('Docker did not return an Ollama container ID')
        started_seen = False
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            watch.check()
            if proc is not None:
                check_server()
                # The launcher verifies the listening socket belongs to its Job Object
                # before emitting AUTOBENCH_SERVER_PID=.
                head = log_path.read_bytes()[:8192]
                if not started_seen and b'AUTOBENCH_SERVER_START' in head:
                    t0 = time.monotonic()
                    started_seen = True
                if b'AUTOBENCH_SERVER_PID=' not in head:
                    time.sleep(0.1)
                    continue
            try:
                request('/api/tags', timeout=5)
                break
            except (subprocess.SubprocessError, ValueError):
                time.sleep(0.5)
        else:
            raise RuntimeError('Ollama server did not become ready')
        startup_s = time.monotonic() - t0

        if mode == 'windows-rocm':
            check_server()
            mf_path = WIN_CACHE_ROOT / f'Modelfile-{label}'
            mf_path.write_text(f'FROM {_win_path(fixture)}\nPARAMETER num_ctx {ctx}\n')
            _watched_command(
                watch, [str(exe), 'create', 'bench-model', '-f', _win_path(mf_path)],
                cwd=exe.parent, env=env, timeout=300, on_poll=check_server,
            )
        else:
            modelfile = f'FROM /weights/{fixture.name}\nPARAMETER num_ctx {ctx}\n'
            _watched_command(
                watch, ['docker', 'exec', '-i', container_id, 'sh', '-c',
                        'cat > /tmp/Modelfile && ollama create bench-model -f /tmp/Modelfile'],
                data=modelfile.encode(), timeout=300,
            )

        watch.check()
        mem_start = len(watch.samples)
        idle_mib = watch.summary(mem_start - 1)['gpu_peak_used_mib']
        request('/api/generate', {
            'model': 'bench-model', 'prompt': 'Say ready.', 'stream': False,
            'options': {'num_predict': 8, 'temperature': 0, 'seed': 42, 'num_ctx': ctx},
        }, timeout=180)
        _wait_for_gpu_load(watch, mem_start, idle_mib, log_path)

        # Each arm starts a fresh server. Vary prefixes within an arm only.
        short_prompt_eval_s, short_decs = [], []
        short_prompts = (
            [f'[sample-{idx}] {p}' for idx, p in enumerate(bench_prompts.PROMPTS[:4], 1)]
            if use_bench_prompts
            else [f'[sample-{idx}] Reply with one word: ready' for idx in range(1, 5)]
        )
        for idx, s_prompt in enumerate(short_prompts, 1):
            r = request('/api/generate', {
                'model': 'bench-model', 'prompt': s_prompt, 'stream': False, 'think': False,
                'options': {'num_predict': short_decode_tokens, 'temperature': 0, 'top_k': 1, 'seed': 42, 'num_ctx': ctx},
            }, timeout=180)
            pe_ns = r.get('prompt_eval_duration') or 1
            ev_n = r.get('eval_count') or 0
            ev_ns = r.get('eval_duration') or 1
            short_prompt_eval_s.append(pe_ns / 1e9)
            if ev_n > 0:
                tps = ev_n / (ev_ns / 1e9)
                short_decs.append(tps)
                print(f'SAMPLE {label} {idx} {tps:.3f}', flush=True)

        prefills = {}
        base_text = 'The quick brown fox jumps over the lazy dog. ' * 25000
        bank_root = prompt_bank_dir or ((run_dir.parents[2] if len(run_dir.parents) > 2 else run_dir) / 'prompt-bank')
        bank = PromptBank(bank_root)
        cal_key = f'ollama-{fixture.stem}'
        for length in prefill_lengths:
            if prefill_repeats is not None or suite_revision is not None:
                warmups, reps = reps_for_suite(length, suite_revision=suite_revision, repeats=prefill_repeats)
            else:
                warmups, reps = prefill_warmups, 1

            def _make_prompt_with_est(tag: str, est_n: int) -> str:
                if use_bench_prompts:
                    doc, _ = bench_prompts.document(est_n, seed=length + (abs(hash(tag)) % 997), needles=1)
                    return f'[{tag}] {doc}'
                return f'[{tag}] ' + base_text[:int(est_n * 4.45)] + '\nAnswer with one word: OK'

            est_n = int(length)
            cal_info: dict | None = None
            if calibrate_lengths:
                def _measure_tok(txt: str) -> int:
                    rr = request('/api/generate', {
                        'model': 'bench-model', 'prompt': txt, 'stream': False, 'think': False,
                        'options': {'num_predict': 1, 'temperature': 0, 'top_k': 1, 'seed': 42, 'num_ctx': ctx},
                    }, timeout=300)
                    cnt = rr.get('prompt_eval_count')
                    if cnt is None:
                        raise RuntimeError('Ollama omitted prompt_eval_count during length calibration')
                    return int(cnt)

                cal_info = bank.get_or_build_calibrated_text(
                    cal_key,
                    length,
                    lambda n: _make_prompt_with_est(f'cal-{length}', n),
                    _measure_tok,
                    variant='bench' if use_bench_prompts else 'fox',
                )
                est_n = int(cal_info['estimate_arg'])

            def _make_prompt(tag: str, _est: int = est_n) -> str:
                return _make_prompt_with_est(tag, _est)

            for w in range(warmups):
                request('/api/generate', {
                    'model': 'bench-model', 'prompt': _make_prompt(f'warm-{length}-{w}'), 'stream': False, 'think': False,
                    'options': {'num_predict': 4, 'temperature': 0, 'top_k': 1, 'seed': 42, 'num_ctx': ctx},
                }, timeout=600)

            probes = []
            for rep in range(reps):
                tag = f'cold-{length}' if reps == 1 else f'cold-{length}-r{rep + 1}'
                prompt = _make_prompt(tag)
                r = request('/api/generate', {
                    'model': 'bench-model', 'prompt': prompt, 'stream': False, 'think': False,
                    'options': {'num_predict': decode_tokens, 'temperature': 0, 'top_k': 1, 'seed': 42, 'num_ctx': ctx},
                }, timeout=600)
                raw_pe_n = r.get('prompt_eval_count')
                if raw_pe_n is None:
                    if strict_counts:
                        raise RuntimeError(f'Ollama response missing prompt_eval_count at target {length}')
                    pe_n = length
                    prompt_n_provenance = 'missing'
                else:
                    pe_n = int(raw_pe_n)
                    prompt_n_provenance = 'observed'
                pe_ns = r.get('prompt_eval_duration') or 1
                raw_ev_n = r.get('eval_count')
                if raw_ev_n is None and strict_counts:
                    raise RuntimeError(f'Ollama response missing eval_count at target {length}')
                ev_n = int(raw_ev_n) if raw_ev_n is not None else 1
                ev_ns = r.get('eval_duration') or 1
                pp_tps = pe_n / (pe_ns / 1e9)
                tg_tps = ev_n / (ev_ns / 1e9)
                print(f'PREFILL {label} {length} pp={pp_tps:.1f} tg={tg_tps:.1f}', flush=True)
                timings = {
                    'prompt_n': pe_n,
                    'prompt_n_provenance': prompt_n_provenance,
                    'cache_n': 0 if not strict_counts else None,
                    'cache_n_provenance': 'unreported_by_ollama',
                    'prompt_ms': pe_ns / 1e6,
                    'prompt_per_second': pp_tps,
                    'predicted_n': ev_n,
                    'decode_tokens_counted': ev_n,
                    'decode_ms': ev_ns / 1e6,
                    'decode_formula': 'n',
                    'predicted_ms': ev_ns / 1e6,
                    'predicted_per_second': tg_tps,
                    'finish_reason': r.get('done_reason'),
                }
                probes.append({
                    'timings': timings,
                    'prompt_eval_s': pe_ns / 1e9,
                    'sources': {
                        'prefill': 'server',
                        'decode': 'server',
                        'ttft': 'non_streaming_prompt_eval',
                    },
                })
            med_pp = statistics.median(p['timings']['prompt_per_second'] for p in probes)
            med_tg = statistics.median(p['timings']['predicted_per_second'] for p in probes)
            med_pe_s = statistics.median(p['prompt_eval_s'] for p in probes)
            prefills[str(length)] = {
                'timings': {
                    **probes[-1]['timings'],
                    'prompt_per_second': med_pp,
                    'predicted_per_second': med_tg,
                },
                'prompt_tok_s': med_pp,
                'decode_tok_s': med_tg,
                'prompt_eval_s': med_pe_s,
                'samples': probes,
            }

        watch.check()
        eff_bundle = None
        if log_path.is_file():
            try:
                eff_bundle = parse_effective_config_with_provenance(
                    {}, log_path.read_text(errors='ignore'), engine='ollama'
                )
            except OSError:
                eff_bundle = None
        return {
            'label': label,
            'startup_s': startup_s,
            'c1_decode': statistics.median(short_decs) if short_decs else 0.0,
            'ttft_short_s': statistics.median(short_prompt_eval_s) if short_prompt_eval_s else 0.0,
            'ttft_timing_origin': 'non_streaming_prompt_eval',
            'cohort_kind': 'approximate_text_api',
            'os_driver_abi': 'windows-native-hip' if windows else 'linux-rocm-docker',
            'kv_encoding': kv_cache_type,
            'effective_config': eff_bundle['values'] if eff_bundle else None,
            'effective_config_provenance': eff_bundle['provenance'] if eff_bundle else None,
            'placement': eff_bundle['placement'] if eff_bundle else None,
            'residency_class': eff_bundle['residency_class'] if eff_bundle else 'residency_unverified',
            'prefills': prefills,
            'memory': watch.summary(mem_start),
            'ok': True,
        }
    finally:
        if windows:
            if proc is not None:
                _stop_windows_server(proc)
        else:
            # Defer cancellation until Docker has removed the owned container.
            cancelled = False

            def defer_term(*_):
                nonlocal cancelled
                cancelled = True

            previous = signal.signal(signal.SIGTERM, defer_term)
            try:
                if not container_id and cid_path.is_file():
                    container_id = cid_path.read_text().strip()
                if container_id:
                    try:
                        res = subprocess.run(['docker', 'logs', container_id], capture_output=True,
                                             text=True, timeout=10)
                        log_path.write_text((res.stdout or '') + '\n' + (res.stderr or ''))
                    except Exception:
                        pass
                    finally:
                        subprocess.run(['docker', 'rm', '-f', container_id], stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=20, check=True)
                cid_path.unlink(missing_ok=True)
            finally:
                signal.signal(signal.SIGTERM, previous)
                if cancelled:
                    signal.raise_signal(signal.SIGTERM)


def run(job: dict, run_dir: Path) -> None:
    staging = json.loads((run_dir / 'ollama-staging.json').read_text())
    profile = job['profile']
    fixture = Path(staging['fixture'])
    ctx = int(profile.get('context_size', 131072))
    prefill_lengths = [int(x) for x in profile.get('prefill_lengths', [4096, 8192, 16384, 32768, 65536, 130048])]
    decode_tokens = int(profile.get('context_decode_tokens', 64))
    if staging.get('mode') == 'windows-rocm':
        same_build = staging.get('baseline_tag') == staging.get('candidate_tag')
    else:
        same_build = staging.get('baseline_image') == staging.get('candidate_image')

    sensor_name = f'autobench-ollama-sensor-{os.getpid()}'
    shutil.copyfile(HERE.parent / 'harness' / 'memprobe.py', run_dir / 'memprobe.py')
    rocm_gguf.configure(root=run_dir, model_root=run_dir.parent, ctx=ctx, aux=sensor_name, candidate='ollama')

    restore = False
    probe_proc = None
    watch = None
    is_win_mode = staging.get('mode') == 'windows-rocm'
    selection = profile.get('gpu')
    gpu = str(selection if selection is not None else '').strip() or os.environ.get('LABFLOW_GPU', '').strip()
    if is_win_mode:
        if gpu and gpu != 'default':
            raise ValueError(f'Windows Ollama adapter only supports default GPU selection, got {gpu!r}')
    else:
        gpu = rocm_gguf.single_gpu(gpu)

    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)

    previous_sigterm = signal.signal(signal.SIGTERM, interrupt)
    try:
        if ROUTER:
            st = subprocess.run(['docker', 'inspect', '--format', '{{.State.Running}}', ROUTER],
                                capture_output=True, text=True, timeout=15)
            restore = st.returncode == 0 and st.stdout.strip() == 'true'
            if restore:
                subprocess.run(['docker', 'stop', '-t', '60', ROUTER], check=True, timeout=75)
        if is_win_mode:
            probe_proc = _start_windows_memprobe(run_dir)
            watch = _WindowsMemWatch(probe_proc)
        else:
            cmd = rocm_gguf.rocm_sensor_command(sensor_name, SENSOR_IMAGE, run_dir, native_linux=True, gpu=gpu)
            probe_proc = rocm_gguf.spawn_sensor(cmd, run_dir)
            watch = rocm_gguf.Watch(probe_proc)
        deadline = time.monotonic() + watch.startup_timeout
        while watch.last is None and not watch.error and time.monotonic() < deadline:
            time.sleep(0.2)
        watch.check()

        kv_cache_type = str(profile.get('kv_cache_type') or profile.get('kv_encoding') or 'f16')
        suite_revision = profile.get('suite_revision')
        prefill_repeats = profile.get('prefill_repeats')
        short_decode_tokens = int(profile.get('decode_tokens', 128 if suite_revision else 32))
        use_bench = bool(profile.get('use_bench_prompts', bool(suite_revision)))

        def _run_one(arm_key, lbl):
            return _measure_arm(
                staging, arm_key, fixture, ctx, prefill_lengths, decode_tokens, watch, lbl, run_dir,
                gpu=gpu, kv_cache_type=kv_cache_type, prefill_repeats=prefill_repeats,
                prefill_warmups=1 if suite_revision else 0, suite_revision=suite_revision,
                short_decode_tokens=short_decode_tokens, use_bench_prompts=use_bench,
                strict_counts=bool(profile.get('strict_counts', bool(suite_revision))),
                calibrate_lengths=bool(profile.get('calibrate_lengths', bool(suite_revision))),
            )

        before = _run_one('baseline', 'control-before')
        cand = _run_one('candidate', 'candidate')
        after = _run_one('baseline', 'control-after')
        watch.check()
        rows = [before, cand, after]
        with (run_dir / 'ledger.jsonl').open('w') as ledger:
            for r in rows:
                ledger.write(json.dumps(r) + '\n')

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
              for length in prefill_lengths],
        ]
        metrics = {
            name: {'baseline': round((fn(before) + fn(after)) / 2, 3), 'matched': round(fn(cand), 3)}
            for name, fn in measured
        }
        verdict, reason, verdict_details = judge_gguf_screen(
            before, cand, after, prefill_lengths, same_build=same_build, context_size=ctx
        )
        watch.check()
        write(run_dir / 'result.json', {
            'verdict': verdict,
            'metrics': metrics,
            'reason': reason,
            'verdict_details': verdict_details,
            'cohort_kind': 'approximate_text_api',
            'os_driver_abi': 'windows-native-hip' if is_win_mode else 'linux-rocm-docker',
            'kv_encoding': kv_cache_type,
            'residency_class': cand.get('residency_class', 'residency_unverified'),
            'config': {
                'effective': cand.get('effective_config'),
                'baseline_effective': before.get('effective_config'),
                'effective_match': cand.get('effective_config') == before.get('effective_config'),
            },
            'attempts': ['control-before', 'candidate', 'control-after'],
        })
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            rocm_gguf.stop_sensor(probe_proc, watch)
        finally:
            try:
                if restore:
                    subprocess.run(['docker', 'start', ROUTER], check=True, timeout=60)
            finally:
                signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == '__main__':
    action, job_path, run_path = sys.argv[1], sys.argv[2], sys.argv[3]
    {'prepare': prepare, 'run': run}[action](json.loads(Path(job_path).read_text()), Path(run_path))
