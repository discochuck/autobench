#!/usr/bin/env python3
"""Stage and benchmark Ollama releases across 4K-128K context on a pinned GGUF.

On WSL2 with AMD GPUs, stock Linux `ollama/ollama:rocm` segfaults in `/dev/dxg`
GPU discovery and falls back to CPU. This adapter automatically stages the
official Windows native `ollama-windows-amd64.zip` + `ollama-windows-amd64-rocm.zip`
release binaries on WSL2 and runs `ollama.exe serve` directly on the Windows
ROCm/HIP driver (with `HIP_VISIBLE_DEVICES=1` for discrete RX 9070 XT).
On native Linux hosts, it uses Docker (`ollama/ollama:rocm`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from autobench import write
from benchmark_workloads import judge_gguf_screen
from harness import rocm_gguf

ROUTER = os.environ.get('AUTOBENCH_ROUTER_CONTAINER', 'omarchy-amd-llm-server-1')
SENSOR_IMAGE = 'sha256:ae608f9d76101704c6b0f0e5f915c2f3ccacde71feb584e1ead6d3076fcf203c'
PORT = 11439
WIN_CACHE_ROOT = Path('/mnt/c/Users/chuck/ollama-bench')


def _is_wsl2() -> bool:
    return Path('/dev/dxg').exists() and Path('/mnt/c/Users/chuck').is_dir()


def _http_json(path: str, payload: dict | None = None, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(
        f'http://127.0.0.1:{PORT}{path}',
        data=data,
        headers={'Content-Type': 'application/json'} if data is not None else {},
    )
    with urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode(errors='replace')
    lines = [l for l in raw.splitlines() if l.strip()]
    return json.loads(lines[-1]) if lines else {}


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


def _windows_env(ctx: int, models_win: str) -> dict[str, str]:
    env = dict(os.environ)
    env.update({
        'OLLAMA_HOST': f'127.0.0.1:{PORT}',
        'OLLAMA_MODELS': models_win,
        'OLLAMA_FLASH_ATTENTION': '1',
        'OLLAMA_KV_CACHE_TYPE': 'q4_0',
        'OLLAMA_CONTEXT_LENGTH': str(ctx),
        'OLLAMA_VULKAN': '0',
        'HIP_VISIBLE_DEVICES': os.environ.get('AUTOBENCH_WIN_HIP_DEVICE', '1'),
        'ROCR_VISIBLE_DEVICES': os.environ.get('AUTOBENCH_WIN_HIP_DEVICE', '1'),
        'WSLENV': ':'.join([
            'OLLAMA_HOST', 'OLLAMA_MODELS', 'OLLAMA_FLASH_ATTENTION',
            'OLLAMA_KV_CACHE_TYPE', 'OLLAMA_CONTEXT_LENGTH', 'OLLAMA_VULKAN',
            'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES',
        ]),
    })
    return env


def _kill_windows_ollama() -> None:
    subprocess.run(
        ['taskkill.exe', '/F', '/IM', 'ollama.exe'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _measure_arm(staging: dict, target_key: str, fixture: Path, ctx: int, prefill_lengths: list[int],
                 decode_tokens: int, watch: rocm_gguf.Watch, label: str, run_dir: Path) -> dict:
    mode = staging.get('mode', 'docker-rocm')
    log_path = run_dir / f'server-{label}.log'
    proc = None
    cname = f'autobench-ollama-{label}-{os.getpid()}'

    t0 = time.monotonic()
    if mode == 'windows-rocm':
        exe = Path(staging[f'{target_key}_exe'])
        models_dir = WIN_CACHE_ROOT / 'models'
        models_dir.mkdir(parents=True, exist_ok=True)
        models_win = _win_path(models_dir)
        env = _windows_env(ctx, models_win)
        _kill_windows_ollama()
        time.sleep(0.5)
        log_f = log_path.open('w')
        proc = subprocess.Popen(
            [str(exe), 'serve'],
            cwd=str(exe.parent),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
    else:
        image = staging[f'{target_key}_image']
        subprocess.run(['docker', 'rm', '-f', cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cmd = [
            'docker', 'run', '-d', '--rm', '--name', cname,
            '--device', '/dev/kfd', '--device', '/dev/dri',
            '-p', f'127.0.0.1:{PORT}:11434',
            '-e', 'OLLAMA_FLASH_ATTENTION=1',
            '-e', 'OLLAMA_KV_CACHE_TYPE=q4_0',
            '-e', f'OLLAMA_CONTEXT_LENGTH={ctx}',
            '-v', f'{fixture.parent}:/weights:ro',
            image,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    try:
        for _ in range(90):
            try:
                _http_json('/api/tags', timeout=5)
                break
            except Exception:
                if proc is not None and proc.poll() is not None:
                    raise RuntimeError(f'ollama.exe exited early with code {proc.returncode}')
                time.sleep(0.5)
        else:
            raise RuntimeError('Ollama server did not become ready')
        startup_s = time.monotonic() - t0

        if mode == 'windows-rocm':
            mf_path = WIN_CACHE_ROOT / f'Modelfile-{label}'
            mf_path.write_text(f'FROM {_win_path(fixture)}\nPARAMETER num_ctx {ctx}\n')
            subprocess.run(
                [str(exe), 'create', 'bench-model', '-f', _win_path(mf_path)],
                cwd=str(exe.parent),
                env=env,
                check=True,
                timeout=300,
            )
        else:
            modelfile = f'FROM /weights/{fixture.name}\nPARAMETER num_ctx {ctx}\n'
            subprocess.run(
                ['docker', 'exec', '-i', cname, 'sh', '-c', 'cat > /tmp/Modelfile && ollama create bench-model -f /tmp/Modelfile'],
                input=modelfile.encode('utf-8'),
                check=True,
                timeout=300,
            )

        mem_start = len(watch.samples)
        _http_json('/api/generate', {
            'model': 'bench-model', 'prompt': 'Say ready.', 'stream': False,
            'options': {'num_predict': 8, 'temperature': 0, 'seed': 42, 'num_ctx': ctx},
        }, timeout=180)

        # Verify model actually loaded onto GPU (prevent silent CPU fallback hangs)
        warm_mem = watch.summary(mem_start)
        if warm_mem['gpu_peak_used_mib'] < 1500:
            raise RuntimeError(
                f"Ollama appears to be running on CPU (GPU peak VRAM only {warm_mem['gpu_peak_used_mib']:.0f} MiB). "
                f"Check {log_path}."
            )

        short_ttfts, short_decs = [], []
        for idx in range(1, 5):
            r = _http_json('/api/generate', {
                'model': 'bench-model', 'prompt': 'Reply with one word: ready', 'stream': False,
                'options': {'num_predict': 32, 'temperature': 0, 'seed': 42, 'num_ctx': ctx},
            }, timeout=180)
            pe_ns = r.get('prompt_eval_duration') or 1
            ev_n = r.get('eval_count') or 0
            ev_ns = r.get('eval_duration') or 1
            short_ttfts.append(pe_ns / 1e9)
            if ev_n > 0:
                tps = ev_n / (ev_ns / 1e9)
                short_decs.append(tps)
                print(f'SAMPLE {label} {idx} {tps:.3f}', flush=True)

        prefills = {}
        base_text = 'The quick brown fox jumps over the lazy dog. ' * 20000
        for length in prefill_lengths:
            prompt = base_text[:length * 4] + '\nAnswer with one word: OK'
            r = _http_json('/api/generate', {
                'model': 'bench-model', 'prompt': prompt, 'stream': False,
                'options': {'num_predict': decode_tokens, 'temperature': 0, 'seed': 42, 'num_ctx': ctx},
            }, timeout=600)
            pe_n = r.get('prompt_eval_count') or length
            pe_ns = r.get('prompt_eval_duration') or 1
            ev_n = r.get('eval_count') or 1
            ev_ns = r.get('eval_duration') or 1
            pp_tps = pe_n / (pe_ns / 1e9)
            tg_tps = ev_n / (ev_ns / 1e9)
            print(f'PREFILL {label} {length} pp={pp_tps:.1f} tg={tg_tps:.1f}', flush=True)
            timings = {
                'prompt_n': pe_n, 'prompt_ms': pe_ns / 1e6, 'prompt_per_second': pp_tps,
                'predicted_n': ev_n, 'predicted_ms': ev_ns / 1e6, 'predicted_per_second': tg_tps,
            }
            prefills[str(length)] = {
                'timings': timings,
                'prompt_tok_s': pp_tps,
                'decode_tok_s': tg_tps,
                'ttft_s': pe_ns / 1e9,
                'samples': [{'timings': timings}],
            }

        return {
            'label': label,
            'startup_s': startup_s,
            'c1_decode': statistics.median(short_decs) if short_decs else 0.0,
            'ttft_short_s': statistics.median(short_ttfts) if short_ttfts else 0.0,
            'prefills': prefills,
            'memory': watch.summary(mem_start),
            'ok': True,
        }
    finally:
        if mode == 'windows-rocm':
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            _kill_windows_ollama()
            try:
                log_f.close()
            except Exception:
                pass
        else:
            try:
                res = subprocess.run(['docker', 'logs', cname], capture_output=True, text=True, timeout=10)
                log_path.write_text((res.stdout or '') + '\n' + (res.stderr or ''))
            except Exception:
                pass
            subprocess.run(['docker', 'rm', '-f', cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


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
    if ROUTER:
        st = subprocess.run(['docker', 'inspect', '--format', '{{.State.Running}}', ROUTER],
                            capture_output=True, text=True)
        restore = st.returncode == 0 and st.stdout.strip() == 'true'
        if restore:
            subprocess.run(['docker', 'stop', '-t', '60', ROUTER], check=True)

    probe_proc = None
    watch = None
    try:
        subprocess.run(['docker', 'rm', '-f', sensor_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rocm_gguf.command(
            'docker', 'run', '--pull', 'never', '-d', '--name', sensor_name,
            '--network', 'none', '--memory', '2g', '--device', '/dev/dxg',
            '-e', 'HSA_ENABLE_DXG_DETECTION=1',
            '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
            '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/x86_64-linux-gnu/libdxcore.so:ro',
            '-v', f'{run_dir}:/models/{run_dir.name}:ro',
            '--entrypoint', '/bin/sleep', SENSOR_IMAGE, '86400',
        )
        probe_proc = subprocess.Popen(
            ['docker', 'exec', sensor_name, 'python3', '-u', f'/models/{run_dir.name}/memprobe.py'],
            stdout=subprocess.PIPE, stderr=(run_dir / 'sensor.stderr').open('w'), text=True,
        )
        watch = rocm_gguf.Watch(probe_proc)
        deadline = time.monotonic() + 20
        while watch.last is None and time.monotonic() < deadline:
            time.sleep(0.2)
        watch.check()

        before = _measure_arm(staging, 'baseline', fixture, ctx, prefill_lengths, decode_tokens, watch, 'control-before', run_dir)
        cand = _measure_arm(staging, 'candidate', fixture, ctx, prefill_lengths, decode_tokens, watch, 'candidate', run_dir)
        after = _measure_arm(staging, 'baseline', fixture, ctx, prefill_lengths, decode_tokens, watch, 'control-after', run_dir)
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
        write(run_dir / 'result.json', {
            'verdict': verdict,
            'metrics': metrics,
            'reason': reason,
            'verdict_details': verdict_details,
            'attempts': ['control-before', 'candidate', 'control-after'],
        })
    finally:
        if watch:
            watch.done.set()
        if probe_proc:
            probe_proc.terminate()
            try:
                probe_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                probe_proc.kill()
        subprocess.run(['docker', 'rm', '-f', sensor_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if restore:
            subprocess.run(['docker', 'start', ROUTER], check=False)


if __name__ == '__main__':
    action, job_path, run_path = sys.argv[1], sys.argv[2], sys.argv[3]
    {'prepare': prepare, 'run': run}[action](json.loads(Path(job_path).read_text()), Path(run_path))
