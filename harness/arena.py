"""First-class counterbalanced cross-engine arena runner for Autobench."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autobench_stats import resolve_screening_tier
import benchmark_card
from harness import bench_prompts
from harness.contention import compute_reserve_mib, preflight_telemetry_check
from harness.effective_config import explicit_perf_flags, parse_effective_config_with_provenance, parse_placement_and_residency
from harness.prompt_bank import PromptBank, token_ids_sha256
from harness.windows_gpu import windows_gpu
import leaderboard


def select_track_profiles(
    config: dict[str, Any],
    track_id: str,
    *,
    profile_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Select runnable profiles belonging to `track_id` (or explicit `profile_ids`)."""
    runnable = [p for p in config.get('profiles', []) if p.get('command')]
    if profile_ids:
        wanted = set(profile_ids)
        selected = [p for p in runnable if p.get('profile_id') in wanted]
        missing = sorted(wanted - {p.get('profile_id') for p in selected})
        if missing:
            raise ValueError(f'Unknown or non-runnable arena profile_id(s): {", ".join(missing)}')
        return selected

    selected = [p for p in runnable if p.get('track_id') == track_id]
    if not selected:
        available = sorted({str(p.get('track_id')) for p in runnable if p.get('track_id')})
        raise ValueError(f'No runnable profiles for track_id {track_id!r}. Available: {", ".join(available)}')
    return selected


def build_arena_schedule(profile_ids: list[str], *, blocks: int = 1) -> list[dict[str, Any]]:
    """Build a mirrored counterbalanced multi-engine launch schedule.

    Block 1 runs [A, B, C, ...]; Block 2 runs [..., C, B, A]; alternating per block
    so thermal/frequency drift cancels out across engines in the same ranked session.
    """
    if not profile_ids:
        raise ValueError('Arena requires at least one profile')
    k = max(1, int(blocks))
    schedule: list[dict[str, Any]] = []
    launch = 0
    for block in range(1, k + 1):
        order = list(profile_ids) if block % 2 == 1 else list(reversed(profile_ids))
        for pid in order:
            launch += 1
            schedule.append({'launch': launch, 'block': block, 'profile_id': pid})
    return schedule


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 360.0) -> dict[str, Any]:
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    req = Request(url, data=data, headers={'Content-Type': 'application/json'} if data else {})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _docker_rm(name: str) -> None:
    subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


class _ArenaGpuPoller:
    """Lightweight target-adapter WDDM dedicated-VRAM poller during an arena arm launch."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self.idle = windows_gpu() or {}
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = windows_gpu()
            if snap:
                snap['time'] = time.time()
                self.samples.append(snap)
            self._stop.wait(1.0)

    def __enter__(self) -> '_ArenaGpuPoller':
        self._t.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        self._t.join(timeout=5)

    def summary(self) -> dict[str, Any]:
        used = [float(s['used_mib']) for s in self.samples if s.get('used_mib') is not None]
        free = [float(s['free_mib']) for s in self.samples if s.get('free_mib') is not None]
        total = float(self.idle.get('total_mib') or (self.samples[0].get('total_mib') if self.samples else 16191.5))
        idle_used = float(self.idle.get('used_mib', 0.0))
        reserve = compute_reserve_mib(is_display=True, foreign_peak_mib=idle_used)
        peak = max(used) if used else idle_used
        ceiling = total - reserve
        return {
            'adapter': self.idle.get('name'),
            'luid': self.idle.get('luid'),
            'total_mib': round(total, 2),
            'idle_used_mib': round(idle_used, 2),
            'peak_used_mib': round(peak, 2),
            'min_free_mib': round(min(free), 2) if free else None,
            'reserve_mib': round(reserve, 2),
            'reserve_ceiling_mib': round(ceiling, 2),
            'within_reserve': peak <= ceiling,
            'n_samples': len(used),
        }


def _adapter_kind(profile: dict[str, Any]) -> str:
    cmd = ' '.join(str(x) for x in (profile.get('command') or []))
    if 'maya-ik2' in cmd:
        return 'maya_ik2'
    if 'rustingstrata-engine.py' in cmd:
        return 'rustingstrata'
    if 'strata-engine.py' in cmd:
        return 'strata'
    if 'ollama-engine.py' in cmd:
        return 'ollama'
    return 'llama_family'


def _free_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def _run_llama_family_launch(
    profile: dict[str, Any],
    *,
    lengths: tuple[int, ...],
    warmups: int,
    reps: int,
    decode_tokens: int,
    launch_dir: Path,
    prompt_bank: PromptBank,
    port: int | None = None,
) -> dict[str, Any]:
    port = int(port) if port is not None else _free_localhost_port()
    baseline = profile.get('baseline') or {}
    fixture = Path(profile['fixture']).resolve(strict=True)
    ctx = int(profile.get('context_size', 36864))
    src = str(profile.get('watch') or profile.get('source') or '')
    is_ik = src.endswith('/ik_llama.cpp')
    is_moe = bool(profile.get('is_moe') or 'inkling' in fixture.name.lower())
    runtime_dir = Path(baseline['runtime']).resolve() if baseline.get('runtime') else None
    if runtime_dir is None and baseline.get('archive'):
        # Extract prism archive into launch_dir/runtime if needed
        import tarfile
        rt_out = launch_dir / 'prism-runtime'
        rt_out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(baseline['archive']) as bundle:
            bundle.extractall(rt_out, filter='data')
        servers = list(rt_out.rglob('llama-server'))
        if servers:
            runtime_dir = servers[0].parent.resolve()

    image = str(baseline.get('image') or profile.get('image') or '')
    if not image:
        raise RuntimeError(f'Profile {profile.get("profile_id")} lacks a pinned Docker image')
    entrypoint = '/rt/llama-server' if runtime_dir else '/app/llama-server'
    extra_cfg = [*profile.get('default_engine_flags', []), *profile.get('engine_flags', [])]
    has_lv = any(str(f) in ('-lv', '--log-verbosity') for f in extra_cfg)
    server_args = [
        '--model', '/weights/model.gguf',
        '--host', '0.0.0.0', '--port', '8080',
        '--ctx-size', str(ctx),
        '--n-gpu-layers', str(profile.get('gpu_layers', 99)),
        '--parallel', '1',
        *([] if is_ik else ['--fit', 'off']),
        *([] if is_ik or has_lv else ['-lv', '4']),
        *explicit_perf_flags(profile, is_ik=is_ik),
        *extra_cfg,
    ]
    cname = f'autobench-arena-{launch_dir.name}'
    _docker_rm(cname)
    cmd = [
        'docker', 'run', '--pull', 'never', '-d', '--name', cname,
        '--memory', '20g', '--memory-swap', '20g',
        '--device', '/dev/dxg',
        '-e', 'HSA_ENABLE_DXG_DETECTION=1',
        '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
        '-v', f'{fixture}:/weights/model.gguf:ro',
        '-p', f'127.0.0.1:{port}:8080',
    ]
    if runtime_dir:
        cmd += ['-v', f'{runtime_dir}:/rt:ro', '-e', 'LD_LIBRARY_PATH=/rt:/opt/rocm/lib']
    if lf := os.environ.get('LABFLOW_JOB'):
        cmd += ['--label', f'labflow.job={lf}']
    cmd += ['--entrypoint', entrypoint, image, *server_args]

    base_url = f'http://127.0.0.1:{port}'
    tok_key = str(baseline.get('model_sha256') or fixture.stem)[:16]
    out: dict[str, Any] = {'status': 'failed', 'probes': {}}
    t0 = time.monotonic()
    with _ArenaGpuPoller() as poller:
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=60)
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                st = subprocess.run(['docker', 'inspect', '--format', '{{.State.Running}}', cname],
                                    capture_output=True, text=True).stdout.strip()
                if st != 'true':
                    logs = subprocess.run(['docker', 'logs', cname], capture_output=True, text=True)
                    (launch_dir / 'server.log').write_text(logs.stdout + logs.stderr)
                    raise RuntimeError('Server exited during startup: ' + (logs.stdout + logs.stderr)[-600:])
                try:
                    if _http_json(base_url + '/health', timeout=3).get('status') == 'ok':
                        break
                except Exception:
                    pass
                time.sleep(1.0)
            else:
                raise RuntimeError('Startup timeout')
            startup_s = round(time.monotonic() - t0, 3)
            props = {}
            try:
                props = _http_json(base_url + '/props', timeout=10)
            except Exception:
                pass
            logs = subprocess.run(['docker', 'logs', cname], capture_output=True, text=True)
            log_text = logs.stdout + logs.stderr
            (launch_dir / 'server.log').write_text(log_text)
            engine_kind = 'ik_llama' if is_ik else ('prism' if 'prism' in src else ('sensenova' if 'sensenova' in src else 'llama.cpp'))
            eff = parse_effective_config_with_provenance(
                props, log_text, requested_args=server_args, engine=engine_kind, is_moe=is_moe,
            )

            probes: dict[str, Any] = {}
            for target in lengths:
                def _build(n_len: int) -> list[int]:
                    est = n_len
                    for _ in range(7):
                        doc, _ = bench_prompts.document(est, seed=n_len + 77, needles=1)
                        toks = _http_json(base_url + '/tokenize', {'content': doc, 'add_special': True, 'parse_special': True}, timeout=60)['tokens']
                        if len(toks) >= n_len:
                            return toks[:n_len]
                        est = int(est * n_len / max(1, len(toks))) + 64
                    raise RuntimeError(f'Could not build exact {n_len} tokens')

                toks, tok_sha, _ = prompt_bank.get_or_build_token_ids(f'llama-{tok_key}', target, _build)
                for _ in range(warmups):
                    _http_json(base_url + '/completion', {
                        'prompt': toks, 'n_predict': 2, 'temperature': 0, 'top_k': 1, 'seed': 42,
                        'cache_prompt': False, 'ignore_eos': True,
                    }, timeout=360)
                rows = []
                for _ in range(reps):
                    r = _http_json(base_url + '/completion', {
                        'prompt': toks, 'n_predict': decode_tokens, 'temperature': 0, 'top_k': 1, 'seed': 42,
                        'cache_prompt': False, 'ignore_eos': True,
                    }, timeout=360)
                    tm = r.get('timings') or {}
                    if tm.get('prompt_n') != target or tm.get('cache_n', 0) != 0:
                        raise RuntimeError(f'Cold exact mismatch: {tm}')
                    rows.append({
                        'prompt_n': tm['prompt_n'], 'cache_n': tm.get('cache_n', 0),
                        'predicted_n': tm.get('predicted_n'),
                        'prompt_per_second': tm['prompt_per_second'],
                        'predicted_per_second': tm['predicted_per_second'],
                        'submitted_token_ids_sha256': tok_sha,
                    })
                probes[str(target)] = {
                    'n': len(rows), 'prompt_n': target,
                    'prefill_tok_s': round(statistics.median(x['prompt_per_second'] for x in rows), 2),
                    'decode_tok_s': round(statistics.median(x['predicted_per_second'] for x in rows), 2),
                    'samples': rows,
                }
            out.update(
                status='qualified', startup_s=startup_s, probes=probes,
                effective_config=eff['values'], placement=eff['placement'],
                residency_class=eff['residency_class'],
            )
        except Exception as exc:
            out['error'] = str(exc)
        finally:
            logs = subprocess.run(['docker', 'logs', cname], capture_output=True, text=True)
            if logs.stdout or logs.stderr:
                (launch_dir / 'server.log').write_text(logs.stdout + logs.stderr)
            _docker_rm(cname)
    out['gpu_telemetry'] = poller.summary()
    if out['status'] == 'qualified' and not out['gpu_telemetry']['within_reserve']:
        out['status'] = 'reserve_exceeded'
    return out


def _run_maya_ik2_launch(
    profile: dict[str, Any],
    *,
    lengths: tuple[int, ...],
    warmups: int,
    reps: int,
    decode_tokens: int,
    launch_dir: Path,
    prompt_bank: PromptBank,
) -> dict[str, Any]:
    import importlib.util
    spec = importlib.util.spec_from_file_location('maya_ik2_mod', ROOT / 'adapters' / 'maya-ik2-engine.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.measure_single_launch(
        profile, lengths=lengths, warmups=warmups, reps=reps, decode_tokens=decode_tokens,
        launch_dir=launch_dir, prompt_bank=prompt_bank,
    )


WIN_CURL = '/mnt/c/Windows/System32/curl.exe'
WIN_TASKKILL = '/mnt/c/Windows/System32/taskkill.exe'


def _ollama_bench_root(profile: dict[str, Any] | None = None) -> Path:
    if profile and profile.get('ollama_bench_root'):
        return Path(str(profile['ollama_bench_root'])).expanduser()
    if env_root := os.environ.get('AUTOBENCH_OLLAMA_BENCH_ROOT'):
        return Path(env_root).expanduser()
    win_cmd = Path('/mnt/c/Windows/System32/cmd.exe')
    if win_cmd.is_file():
        try:
            win_home = subprocess.check_output(
                [str(win_cmd), '/c', 'echo %USERPROFILE%'],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
            if win_home and not win_home.startswith('%'):
                wsl_home = subprocess.check_output(
                    ['wslpath', '-u', win_home], text=True, stderr=subprocess.DEVNULL, timeout=5,
                ).strip()
                if wsl_home:
                    return Path(wsl_home) / 'ollama-bench'
        except (OSError, subprocess.SubprocessError):
            pass
    return Path.home() / '.cache' / 'autobench' / 'ollama-bench'


def _win_path(path: Path) -> str:
    return subprocess.check_output(['wslpath', '-w', str(path)], text=True).strip()


def _win_http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 360.0) -> dict[str, Any]:
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    cmd = [WIN_CURL, '-q', '-fsS', '--noproxy', '*', '--max-time', str(int(timeout))]
    if data is not None:
        cmd += ['-H', 'Content-Type: application/json', '--data-binary', '@-']
    cmd.append(url)
    proc = subprocess.run(cmd, input=data, capture_output=True, check=True, timeout=timeout + 15)
    return json.loads(proc.stdout.decode('utf-8'))


def _resolve_ollama_exe(profile: dict[str, Any]) -> Path:
    baseline = profile.get('baseline') or {}
    if baseline.get('exe') and Path(baseline['exe']).is_file():
        return Path(baseline['exe']).resolve()
    bench_root = _ollama_bench_root(profile)
    tag = str(baseline.get('tag') or '').strip()
    if tag:
        cand = bench_root / tag / 'ollama.exe'
        if cand.is_file():
            return cand
    found = sorted(bench_root.glob('v*/ollama.exe'))
    if found:
        return found[-1]
    raise FileNotFoundError(f'No Windows ollama.exe found under {bench_root}')


def _resolve_rustingstrata_bin(profile: dict[str, Any], prompt_bank: PromptBank) -> Path:
    baseline = profile.get('baseline') or {}
    if baseline.get('binary') and Path(baseline['binary']).is_file():
        return Path(baseline['binary']).resolve()
    sha = str(baseline.get('binary_sha256') or '').strip()
    artifacts = prompt_bank.root.parent / 'artifacts'
    if sha:
        cand = artifacts / f'rustingstrata-{sha[:16]}.bin'
        if cand.is_file():
            return cand
    found = sorted(artifacts.glob('rustingstrata-*.bin'))
    if found:
        return found[-1]
    raise FileNotFoundError(f'No staged rustingstrata binary found under {artifacts}')


def _run_strata_launch(
    profile: dict[str, Any],
    *,
    lengths: tuple[int, ...],
    warmups: int,
    reps: int,
    decode_tokens: int,
    launch_dir: Path,
    prompt_bank: PromptBank,
) -> dict[str, Any]:
    import importlib.util
    baseline = profile.get('baseline') or {}
    exe_path = Path(baseline['exe']).resolve(strict=True)
    fixture = Path(profile['fixture']).resolve(strict=True)
    ctx = int(profile.get('context_size', 36864))
    draft_mode = str(profile.get('draft_mode', 'off'))
    extra_flags = [*profile.get('default_engine_flags', []), *profile.get('engine_flags', [])]

    tok_key = 'inkling2-' + str(baseline.get('model_sha256') or fixture.stem)[:12]
    maya_spec = importlib.util.spec_from_file_location('maya_ik2_tok', ROOT / 'adapters' / 'maya-ik2-engine.py')
    maya_mod = importlib.util.module_from_spec(maya_spec)
    assert maya_spec and maya_spec.loader
    maya_spec.loader.exec_module(maya_mod)
    tok_py = str(profile.get('tokenizer_python') or maya_mod.DEFAULT_TOK_PY)
    vendor_terminal = str(profile.get('vendor_terminal') or maya_mod.DEFAULT_VENDOR_TERMINAL)
    tok_dir = str(profile.get('tokenizer_dir') or maya_mod.DEFAULT_TOK_DIR)

    toks_by_len: dict[int, tuple[list[int], str]] = {}
    for target in lengths:
        toks, sha, _ = prompt_bank.get_or_build_token_ids(
            tok_key, int(target),
            lambda n: maya_mod.build_inkling_token_ids(n, tok_py=tok_py, vendor_terminal=vendor_terminal, tokenizer_dir=tok_dir),
            metadata={'model': fixture.name, 'tokenizer_dir': tok_dir},
        )
        toks_by_len[int(target)] = (toks, sha)

    native_model = _win_path(fixture)
    env = dict(os.environ, HIP_VISIBLE_DEVICES='1', STRATA_HIP_VMM='0')
    env['WSLENV'] = ':'.join(filter(None, [env.get('WSLENV'), 'HIP_VISIBLE_DEVICES/w', 'STRATA_HIP_VMM/w']))
    cmd = [
        str(exe_path), '--native', native_model, '--serve',
        '--gpu', '0', '--gpus', '1',
        '--max-context', str(ctx), '--parallel', '1',
        '--draft', draft_mode, *[str(x) for x in extra_flags],
    ]
    log_path = launch_dir / 'engine.log'
    out: dict[str, Any] = {'status': 'failed', 'probes': {}}
    t0 = time.monotonic()
    with _ArenaGpuPoller() as poller:
        with log_path.open('w') as err_f:
            proc = subprocess.Popen(
                cmd, cwd=exe_path.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=err_f, text=True, env=env,
            )
            q: queue.Queue[str | None] = queue.Queue()

            def _reader() -> None:
                assert proc.stdout is not None
                for ln in proc.stdout:
                    q.put(ln.strip())
                q.put(None)

            threading.Thread(target=_reader, daemon=True).start()

            def _read(timeout_s: float = 360.0) -> str:
                ln = q.get(timeout=timeout_s)
                if ln is None:
                    raise RuntimeError(f'strata-inkling exited early (rc={proc.poll()})')
                if ln.startswith('ERR '):
                    raise RuntimeError(ln)
                return ln

            def _send(s: str) -> None:
                assert proc.stdin is not None
                proc.stdin.write(s + '\n')
                proc.stdin.flush()

            try:
                while not _read(300.0).startswith('READY'):
                    pass
                startup_s = round(time.monotonic() - t0, 3)

                def _bgen(ids: list[int], sha: str, limit: int) -> dict[str, Any]:
                    _send('BCO 0 ' + str(ids[0]))
                    bcok = _read(120.0)
                    if not bcok.startswith('BCOK '):
                        raise RuntimeError(f'Strata BCO reset failed: {bcok}')
                    _send(f'BGEN 0 {limit} slot_read=1 temperature=0 top_k=1 seed=42 ' + ','.join(map(str, ids)))
                    while not (ln := _read(360.0)).startswith('BDONE '):
                        pass
                    flds = ln.split()
                    out_n = int(flds[2])
                    dec_ms = float(flds[4])
                    pre_ms = float(next(x[5:] for x in flds if x.startswith('read=')))
                    return {
                        'prompt_n': len(ids),
                        'cache_n': 0,
                        'predicted_n': out_n,
                        'prompt_per_second': (1000.0 * len(ids) / pre_ms) if pre_ms > 0 else 0.0,
                        'predicted_per_second': (1000.0 * max(1, out_n - 1) / dec_ms) if dec_ms > 0 and out_n > 1 else 0.0,
                        'submitted_token_ids_sha256': sha,
                    }

                probes: dict[str, Any] = {}
                for target in lengths:
                    ids, sha = toks_by_len[int(target)]
                    for _ in range(warmups):
                        _bgen(ids, sha, 2)
                    rows = [_bgen(ids, sha, decode_tokens) for _ in range(reps)]
                    probes[str(target)] = {
                        'n': len(rows), 'prompt_n': int(target),
                        'prefill_tok_s': round(statistics.median(x['prompt_per_second'] for x in rows), 2),
                        'decode_tok_s': round(statistics.median(x['predicted_per_second'] for x in rows), 2),
                        'samples': rows,
                    }
                out.update(status='qualified', startup_s=startup_s, probes=probes)
            except Exception as exc:
                out['error'] = str(exc)
            finally:
                try:
                    _send('QUIT')
                except Exception:
                    pass
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                subprocess.run([WIN_TASKKILL, '/F', '/IM', 'strata-inkling.exe'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

    log_txt = log_path.read_text(errors='replace') if log_path.is_file() else ''
    if re.search(r'in\s+(?:host\s+)?RAM\b', log_txt, re.I) and 'embedding in pinned host RAM' not in log_txt:
        out['residency_class'] = 'host_offloaded'
    elif 'embedding in pinned host RAM' in log_txt:
        out['residency_class'] = 'gpu_compute_cpu_input_embed'
    else:
        out['residency_class'] = 'residency_unverified'
    out['gpu_telemetry'] = poller.summary()
    if out['status'] == 'qualified' and not out['gpu_telemetry']['within_reserve']:
        out['status'] = 'reserve_exceeded'
    return out


def _run_ollama_launch(
    profile: dict[str, Any],
    *,
    lengths: tuple[int, ...],
    warmups: int,
    reps: int,
    decode_tokens: int,
    launch_dir: Path,
    prompt_bank: PromptBank,
) -> dict[str, Any]:
    exe = _resolve_ollama_exe(profile)
    fixture = Path(profile['fixture']).resolve(strict=True)
    ctx = int(profile.get('context_size', 131072))
    kv = str(profile.get('kv_cache_type') or profile.get('kv_encoding') or 'f16')
    port = _free_localhost_port()
    bench_root = _ollama_bench_root(profile)
    models_dir = bench_root / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OLLAMA_HOST=f'127.0.0.1:{port}',
        OLLAMA_MODELS=_win_path(models_dir),
        OLLAMA_FLASH_ATTENTION='1',
        OLLAMA_KV_CACHE_TYPE=kv,
        OLLAMA_CONTEXT_LENGTH=str(ctx),
        OLLAMA_NUM_PARALLEL='1',
        OLLAMA_KEEP_ALIVE='5m',
    )
    env['WSLENV'] = ':'.join(filter(None, [
        env.get('WSLENV'),
        'OLLAMA_HOST/w', 'OLLAMA_MODELS/w', 'OLLAMA_FLASH_ATTENTION/w',
        'OLLAMA_KV_CACHE_TYPE/w', 'OLLAMA_CONTEXT_LENGTH/w',
        'OLLAMA_NUM_PARALLEL/w', 'OLLAMA_KEEP_ALIVE/w',
    ]))
    base = f'http://127.0.0.1:{port}'
    model_tag = f'bench-arena-{os.getpid()}'
    log_path = launch_dir / 'server.log'
    out: dict[str, Any] = {'status': 'failed', 'probes': {}}
    t0 = time.monotonic()
    with _ArenaGpuPoller() as poller:
        with log_path.open('w') as log_f:
            proc = subprocess.Popen([str(exe), 'serve'], cwd=exe.parent, stdout=log_f, stderr=subprocess.STDOUT, env=env)
            try:
                for _ in range(90):
                    if proc.poll() is not None:
                        raise RuntimeError(f'ollama serve exited early (rc={proc.returncode})')
                    try:
                        _win_http_json(base + '/api/tags', timeout=3)
                        break
                    except Exception:
                        time.sleep(0.5)
                else:
                    raise RuntimeError('Ollama readiness timeout')
                startup_s = round(time.monotonic() - t0, 3)

                mf = bench_root / f'Modelfile-arena-{launch_dir.name}'
                mf.write_text(f'FROM {_win_path(fixture)}\nPARAMETER num_ctx {ctx}\n')
                subprocess.run(
                    [str(exe), 'create', model_tag, '-f', _win_path(mf)],
                    cwd=exe.parent, env=env, check=True, timeout=300,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )

                cal_key = f'ollama-{fixture.stem}'
                probes: dict[str, Any] = {}
                for target in lengths:
                    def _make_text(est_n: int, L: int = int(target)) -> str:
                        doc, _ = bench_prompts.document(est_n, seed=L + 42, needles=1)
                        return f'[cal-{L}] {doc}'

                    def _measure_tok(txt: str) -> int:
                        rr = _win_http_json(base + '/api/generate', {
                            'model': model_tag, 'prompt': txt, 'stream': False, 'think': False,
                            'options': {'num_predict': 1, 'temperature': 0, 'top_k': 1, 'seed': 42, 'num_ctx': ctx},
                        }, timeout=300)
                        return int(rr['prompt_eval_count'])

                    cal = prompt_bank.get_or_build_calibrated_text(
                        cal_key, int(target), _make_text, _measure_tok,
                        variant='bench', tolerance_frac=0.015,
                    )
                    est_n = int(cal['estimate_arg'])
                    for w in range(warmups):
                        doc, _ = bench_prompts.document(est_n, seed=int(target) + 100 + w, needles=1)
                        _win_http_json(base + '/api/generate', {
                            'model': model_tag, 'prompt': f'[warm-{target}-{w}] {doc}',
                            'stream': False, 'think': False,
                            'options': {'num_predict': 4, 'temperature': 0, 'top_k': 1, 'seed': 42, 'num_ctx': ctx},
                        }, timeout=360)
                    rows = []
                    for r_idx in range(reps):
                        doc, _ = bench_prompts.document(est_n, seed=int(target) + 200 + r_idx, needles=1)
                        r = _win_http_json(base + '/api/generate', {
                            'model': model_tag, 'prompt': f'[rep-{target}-{r_idx}] {doc}',
                            'stream': False, 'think': False,
                            'options': {'num_predict': decode_tokens, 'temperature': 0, 'top_k': 1, 'seed': 42, 'num_ctx': ctx},
                        }, timeout=360)
                        pn = int(r.get('prompt_eval_count') or 0)
                        pd = (r.get('prompt_eval_duration') or 1) / 1e9
                        en = int(r.get('eval_count') or 0)
                        ed = (r.get('eval_duration') or 1) / 1e9
                        rows.append({
                            'prompt_n': pn,
                            'predicted_n': en,
                            'prompt_per_second': pn / pd if pd > 0 else 0.0,
                            'predicted_per_second': en / ed if ed > 0 else 0.0,
                        })
                    probes[str(target)] = {
                        'n': len(rows),
                        'prompt_n': int(statistics.median(x['prompt_n'] for x in rows)),
                        'prefill_tok_s': round(statistics.median(x['prompt_per_second'] for x in rows), 2),
                        'decode_tok_s': round(statistics.median(x['predicted_per_second'] for x in rows), 2),
                        'samples': rows,
                    }
                out.update(status='qualified_approx', startup_s=startup_s, probes=probes)
            except Exception as exc:
                out['error'] = str(exc)
            finally:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                subprocess.run([WIN_TASKKILL, '/F', '/IM', 'ollama.exe'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

    log_txt = log_path.read_text(errors='replace') if log_path.is_file() else ''
    parsed_res = parse_placement_and_residency(log_txt, engine='ollama')
    out['placement'] = parsed_res['placement']
    out['residency_class'] = parsed_res['residency_class']
    out['gpu_telemetry'] = poller.summary()
    if out['status'].startswith('qualified') and not out['gpu_telemetry']['within_reserve']:
        out['status'] = 'reserve_exceeded'
    return out


def _run_rustingstrata_launch(
    profile: dict[str, Any],
    *,
    lengths: tuple[int, ...],
    warmups: int,
    reps: int,
    decode_tokens: int,
    launch_dir: Path,
    prompt_bank: PromptBank,
) -> dict[str, Any]:
    binary_path = _resolve_rustingstrata_bin(profile, prompt_bank)
    fixture = Path(profile['fixture']).resolve(strict=True)
    ctx = int(profile.get('context_size', 131072))
    image = str(profile.get('image') or (profile.get('baseline') or {}).get('image') or '')
    if not image:
        raise RuntimeError(f'Profile {profile.get("profile_id")} lacks a pinned Docker image')
    extra_flags = [*profile.get('default_engine_flags', []), *profile.get('engine_flags', [])]
    port = _free_localhost_port()
    cname = f'autobench-arena-rs-{launch_dir.name}'
    _docker_rm(cname)
    cache_dir = prompt_bank.root.parent / 'artifacts' / 'rustingstrata-cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        'docker', 'run', '--pull', 'never', '-d', '--name', cname,
        '--memory', '19g', '--memory-swap', '19g', '--device', '/dev/dxg',
        '-e', 'HSA_ENABLE_DXG_DETECTION=1',
        '-e', 'LD_LIBRARY_PATH=/opt/rocm/lib',
        '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
        '-v', f'{binary_path}:/usr/local/bin/rustingstrata:ro',
        '-v', f'{fixture}:/weights/model.gguf:ro',
        '-v', f'{cache_dir}:/root/.cache/rusting_strata',
        '-p', f'127.0.0.1:{port}:8080',
    ]
    if lf := os.environ.get('LABFLOW_JOB'):
        cmd += ['--label', f'labflow.job={lf}']
    cmd += [
        '--entrypoint', '/usr/local/bin/rustingstrata', image,
        'serve', '--model', '/weights/model.gguf', '--gpu', '--backend', 'hip',
        '--ctx', str(ctx), '--addr', '0.0.0.0:8080', '--no-webui',
        '--think', 'false', '--cache-ram', '0', '--alias', 'bench-model',
        *[str(x) for x in extra_flags],
    ]
    base_url = f'http://127.0.0.1:{port}'
    out: dict[str, Any] = {'status': 'failed', 'probes': {}}
    t0 = time.monotonic()

    def _stream_chat(model_id: str, prompt_text: str, max_tokens: int) -> dict[str, Any]:
        payload = {
            'model': model_id,
            'messages': [{'role': 'user', 'content': prompt_text}],
            'max_tokens': max_tokens,
            'temperature': 0, 'top_k': 1, 'seed': 42,
            'stream': True,
            'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': False},
        }
        req = Request(
            base_url + '/v1/chat/completions',
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
        )
        start = time.monotonic()
        first = None
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        with urlopen(req, timeout=600) as resp:
            for raw in resp:
                if not raw.startswith(b'data:'):
                    continue
                chunk = raw[5:].strip()
                if not chunk or chunk == b'[DONE]':
                    continue
                ev = json.loads(chunk)
                if ev.get('error'):
                    raise RuntimeError(str(ev['error']))
                if ev.get('usage'):
                    usage = ev['usage']
                if ev.get('timings'):
                    timings = ev['timings']
                for ch in ev.get('choices') or []:
                    d = ch.get('delta') or {}
                    if (d.get('content') or '') or (d.get('reasoning_content') or ''):
                        if first is None:
                            first = time.monotonic() - start
        wall = time.monotonic() - start
        if first is None:
            first = wall
        pn = int(timings.get('prompt_n') or usage.get('prompt_tokens') or 0)
        en = int(timings.get('predicted_n') or usage.get('completion_tokens') or 0)
        p_ms = float(timings.get('prompt_ms') or (first * 1000.0))
        d_ms = float(timings.get('predicted_ms') or max(1.0, (wall - first) * 1000.0))
        pp = float(timings.get('prompt_per_second') or (1000.0 * pn / p_ms if p_ms > 0 else 0.0))
        tg = float(timings.get('predicted_per_second') or (1000.0 * max(1, en - 1) / d_ms if en > 1 and d_ms > 0 else 0.0))
        return {'prompt_n': pn, 'predicted_n': en, 'prompt_per_second': pp, 'predicted_per_second': tg}

    with _ArenaGpuPoller() as poller:
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=60)
            deadline = time.monotonic() + 360
            model_id = 'bench-model'
            while time.monotonic() < deadline:
                st = subprocess.run(['docker', 'inspect', '--format', '{{.State.Running}}', cname],
                                    capture_output=True, text=True).stdout.strip()
                if st != 'true':
                    logs = subprocess.run(['docker', 'logs', cname], capture_output=True, text=True)
                    (launch_dir / 'server.log').write_text(logs.stdout + logs.stderr)
                    raise RuntimeError('RustingStrata exited during startup: ' + (logs.stdout + logs.stderr)[-600:])
                try:
                    models = _http_json(base_url + '/v1/models', timeout=5).get('data') or []
                    if models:
                        model_id = models[0]['id']
                        break
                except Exception:
                    pass
                time.sleep(1.0)
            else:
                raise RuntimeError('RustingStrata readiness timeout')
            startup_s = round(time.monotonic() - t0, 3)

            cal_key = f'rustingstrata-{fixture.stem}'
            probes: dict[str, Any] = {}
            for target in lengths:
                def _make_text(est_n: int, L: int = int(target)) -> str:
                    doc, _ = bench_prompts.document(est_n, seed=L + 55, needles=1)
                    return f'[rs-cal-{L}] {doc}'

                def _measure_tok(txt: str) -> int:
                    r = _http_json(base_url + '/tokenize', {'content': txt, 'add_special': False, 'parse_special': True}, timeout=60)
                    return len(r['tokens'])

                cal = prompt_bank.get_or_build_calibrated_text(
                    cal_key, int(target), _make_text, _measure_tok,
                    variant='bench', tolerance_frac=0.015,
                )
                est_n = int(cal['estimate_arg'])
                for w in range(warmups):
                    doc, _ = bench_prompts.document(est_n, seed=int(target) + 300 + w, needles=1)
                    _stream_chat(model_id, f'[rs-warm-{target}-{w}] {doc}', 4)
                rows = []
                for r_idx in range(reps):
                    doc, _ = bench_prompts.document(est_n, seed=int(target) + 400 + r_idx, needles=1)
                    rows.append(_stream_chat(model_id, f'[rs-rep-{target}-{r_idx}] {doc}', decode_tokens))
                probes[str(target)] = {
                    'n': len(rows),
                    'prompt_n': int(statistics.median(x['prompt_n'] for x in rows)),
                    'prefill_tok_s': round(statistics.median(x['prompt_per_second'] for x in rows), 2),
                    'decode_tok_s': round(statistics.median(x['predicted_per_second'] for x in rows), 2),
                    'samples': rows,
                }
            out.update(status='qualified_approx', startup_s=startup_s, probes=probes, residency_class='residency_unverified')
        except Exception as exc:
            out['error'] = str(exc)
        finally:
            logs = subprocess.run(['docker', 'logs', cname], capture_output=True, text=True)
            if logs.stdout or logs.stderr:
                (launch_dir / 'server.log').write_text(logs.stdout + logs.stderr)
            _docker_rm(cname)

    out['gpu_telemetry'] = poller.summary()
    if out['status'].startswith('qualified') and not out['gpu_telemetry']['within_reserve']:
        out['status'] = 'reserve_exceeded'
    return out


def _default_arm_runner(
    profile: dict[str, Any],
    *,
    lengths: tuple[int, ...],
    warmups: int,
    reps: int,
    decode_tokens: int,
    launch_dir: Path,
    prompt_bank: PromptBank,
) -> dict[str, Any]:
    kind = _adapter_kind(profile)
    if kind == 'llama_family':
        return _run_llama_family_launch(
            profile, lengths=lengths, warmups=warmups, reps=reps,
            decode_tokens=decode_tokens, launch_dir=launch_dir, prompt_bank=prompt_bank,
        )
    if kind == 'maya_ik2':
        return _run_maya_ik2_launch(
            profile, lengths=lengths, warmups=warmups, reps=reps,
            decode_tokens=decode_tokens, launch_dir=launch_dir, prompt_bank=prompt_bank,
        )
    if kind == 'strata':
        return _run_strata_launch(
            profile, lengths=lengths, warmups=warmups, reps=reps,
            decode_tokens=decode_tokens, launch_dir=launch_dir, prompt_bank=prompt_bank,
        )
    if kind == 'ollama':
        return _run_ollama_launch(
            profile, lengths=lengths, warmups=warmups, reps=reps,
            decode_tokens=decode_tokens, launch_dir=launch_dir, prompt_bank=prompt_bank,
        )
    if kind == 'rustingstrata':
        return _run_rustingstrata_launch(
            profile, lengths=lengths, warmups=warmups, reps=reps,
            decode_tokens=decode_tokens, launch_dir=launch_dir, prompt_bank=prompt_bank,
        )
    raise NotImplementedError(f'Arena direct launch runner for adapter kind {kind!r} is not configured yet')


def _render_arena_cards_and_report(arena_dir: Path, payload: dict[str, Any]) -> None:
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d UTC')
    cards_dir = arena_dir / 'cards'
    track_id = payload['track_id']
    exp_id = payload['ranked_experiment_id']
    lengths = payload['lengths']
    arms = payload['arms']

    _SL = {'qualified': 'qualified', 'qualified_approx': 'approx', 'reserve_exceeded': 'reserve exceeded', 'failed': 'failed'}
    _RL = {
        'all_vram': 'all VRAM', 'gpu_compute_cpu_input_embed': 'GPU compute + CPU embed',
        'host_offloaded': 'host offloaded', 'residency_unverified': 'unverified',
    }

    def _short_label(arm: dict[str, Any]) -> str:
        pid = str(arm['profile_id'])
        if len(arms) <= 3:
            return pid
        mapping = {
            'llama-cpp-': 'llama.cpp',
            'ik-llama-': 'ik_llama',
            'prism-': 'Prism',
            'sensenova-': 'SenseNova',
            'maya-ik2-': 'Maya ik2',
            'strata-': 'Strata',
            'ollama-': 'Ollama',
            'rustingstrata-': 'RustingStrata',
        }
        for pref, nice in mapping.items():
            if pid.startswith(pref):
                suffix = ' (fp8)' if pid.endswith('-fp8') else (' (approx)' if arm.get('status') == 'qualified_approx' else '')
                return nice + suffix
        return pid

    raw_cols = [a['profile_id'] for a in arms]
    card_cols = [_short_label(a) for a in arms]
    if len(set(card_cols)) != len(card_cols):
        card_cols = raw_cols
    def _m(arm, L, key):
        p = (arm.get('probes') or {}).get(str(L))
        return p.get(key) if p else None
    def _n(arm, L):
        p = (arm.get('probes') or {}).get(str(L))
        return p.get('n') if p else None

    # Overview card
    ov_rows = [
        benchmark_card.row(
            card_cols[idx],
            [
                _SL.get(a['status'], a['status']),
                _RL.get(a.get('residency_class'), 'unverified'),
                a.get('gpu_peak_mib'),
                a.get('prefill_32k') if a.get('prefill_32k') is not None else a.get('prefill_4k'),
                a.get('decode_32k') if a.get('decode_32k') is not None else a.get('decode_4k'),
            ],
            note=f"{a['profile_id']} · {a.get('kv_encoding', 'f16')} KV · {a.get('os_driver_abi', 'unknown')}",
        )
        for idx, a in enumerate(arms)
    ]
    benchmark_card.save_card(cards_dir / 'overview', {
        'schema_version': 1,
        'kicker': f'RANKED ARENA  /  {track_id.upper()}  /  {today}',
        'title': f'Autobench Arena — {track_id}',
        'description': f"Experiment {exp_id} · model {payload['model']} · allocated {payload['allocated_ctx']:,} tok · tier {payload['tier']} · counterbalanced blocks={payload['blocks']}.",
        'sections': [{
            **benchmark_card.table(
                'Ranked Arena Overview',
                'Same-session counterbalanced cross-engine summary (median of launch medians).',
                ['Status', 'Residency', 'Peak VRAM (MiB)', '32K Prefill', '32K Decode'],
                ov_rows, digits=1,
            ),
            'axis': 'PROFILE',
        }],
        'details': [
            ['Experiment Contract', f"ranked_experiment_id={exp_id}, tier={payload['tier']}, decode_tokens={payload['decode_tokens']}, lengths={lengths}."],
            ['Preflight Telemetry', f"ok={payload['preflight'].get('ok')}, adapter={payload['preflight'].get('adapter_name')}, free_mib={payload['preflight'].get('free_mib')}."],
        ],
        'sources': ['../../arena-result.json'],
    })

    # Detail card
    benchmark_card.save_card(cards_dir / track_id, {
        'schema_version': 1,
        'kicker': f'ARENA DETAIL  /  {payload["model"]}  /  ALLOCATED {payload["allocated_ctx"]:,} TOK  /  {today}',
        'title': f'{track_id} — Engine Throughput & Residency Detail',
        'description': f'Counterbalanced same-session run ({exp_id}) · median across launch blocks (n = total measured reps per cell).',
        'sections': [
            {
                **benchmark_card.table(
                    'Prefill throughput', 'tok/s · cold populated input context',
                    card_cols,
                    [benchmark_card.row(f'{L:,} tok', [_m(a, L, 'prefill_tok_s') for a in arms],
                                        counts=[_n(a, L) for a in arms]) for L in lengths],
                    digits=1,
                ),
                'axis': 'POPULATED INPUT',
            },
            {
                **benchmark_card.table(
                    'Decode throughput', f'tok/s · {payload["decode_tokens"]}-token post-prefill decode',
                    card_cols,
                    [benchmark_card.row(f'{L:,} tok', [_m(a, L, 'decode_tok_s') for a in arms],
                                        counts=[_n(a, L) for a in arms]) for L in lengths],
                    digits=2,
                ),
                'axis': 'POPULATED INPUT',
            },
            {
                **benchmark_card.table(
                    'Startup, VRAM & Residency', 'Median launch startup (s), max peak VRAM (MiB), observed residency & status',
                    card_cols,
                    [
                        benchmark_card.row('Startup (s)', [a.get('startup_s') for a in arms]),
                        benchmark_card.row('Peak VRAM (MiB)', [a.get('gpu_peak_mib') for a in arms]),
                        benchmark_card.row('Residency', [_RL.get(a.get('residency_class'), 'unverified') for a in arms]),
                        benchmark_card.row('Status', [_SL.get(a['status'], a['status']) for a in arms]),
                    ],
                    digits=1,
                ),
                'axis': 'METRIC',
            },
        ],
        'details': [
            ['Schedule', ', '.join(f"L{s['launch']}:{s['profile_id']}" for s in payload['schedule'])],
            ['Errors', '; '.join(f"{a['profile_id']}: {a.get('error') or 'none'}" for a in arms)[:380]],
        ],
        'sources': ['../../arena-result.json'],
    })

    def _fmt(v, d=1):
        return '—' if v is None else f'{v:,.{d}f}'

    md = [
        f'# Autobench Ranked Arena Report — `{track_id}`',
        '',
        f"- **Experiment ID:** `{exp_id}`",
        f"- **Model:** `{payload['model']}` (`allocated_ctx = {payload['allocated_ctx']:,}`)",
        f"- **Tier / Blocks:** `{payload['tier']}` · `{payload['blocks']}` counterbalanced block(s) · `decode_tokens = {payload['decode_tokens']}`",
        f"- **Receipt:** [arena-result.json](file://{arena_dir / 'arena-result.json'})",
        '',
        '## Infographics & Numeric Receipts',
        '',
        f"- **Overview:** [overview/benchmark.png](file://{cards_dir / 'overview/benchmark.png'}) · [benchmark-metrics.json](file://{cards_dir / 'overview/benchmark-metrics.json'})",
        f"- **Detail:** [{track_id}/benchmark.png](file://{cards_dir / track_id / 'benchmark.png'}) · [benchmark-metrics.json](file://{cards_dir / track_id / 'benchmark-metrics.json'})",
        '',
        '## Results Table',
        '',
        '| Populated Input | ' + ' | '.join(raw_cols) + ' |',
        '|---|' + '|'.join(['---'] * len(raw_cols)) + '|',
    ]
    for L in lengths:
        md.append(f'| **{L:,} tok — Prefill (tok/s)** | ' + ' | '.join(f"{_fmt(_m(a, L, 'prefill_tok_s'))} (`n={_n(a, L) or 0}`)" for a in arms) + ' |')
    for L in lengths:
        md.append(f'| **{L:,} tok — Decode (tok/s)** | ' + ' | '.join(f"{_fmt(_m(a, L, 'decode_tok_s'), 2)} (`n={_n(a, L) or 0}`)" for a in arms) + ' |')
    md.append('| **Startup (s)** | ' + ' | '.join(_fmt(a.get('startup_s'), 2) for a in arms) + ' |')
    md.append('| **Peak VRAM (MiB)** | ' + ' | '.join(_fmt(a.get('gpu_peak_mib'), 1) for a in arms) + ' |')
    md.append('| **Residency Class** | ' + ' | '.join(f"`{a.get('residency_class', 'unverified')}`" for a in arms) + ' |')
    md.append('| **Status** | ' + ' | '.join(f"`{a['status']}`" for a in arms) + ' |')
    md.append('')
    (arena_dir / 'REPORT.md').write_text('\n'.join(md) + '\n')


def run_arena(
    config: dict[str, Any],
    state_dir: Path,
    track_id: str,
    *,
    profile_ids: list[str] | None = None,
    blocks: int = 1,
    tier: str = 'fast',
    decode_tokens: int = 64,
    dry_run: bool = False,
    skip_preflight: bool = False,
    out_dir: Path | None = None,
    arm_runner: Callable[..., dict[str, Any]] | None = None,
    preflight_fn: Callable[..., dict[str, Any]] | None = None,
    update_leaderboard: bool = True,
) -> dict[str, Any]:
    """Execute a counterbalanced cross-engine arena campaign and publish cards + leaderboard."""
    selected = select_track_profiles(config, track_id, profile_ids=profile_ids)
    pids = [str(p['profile_id']) for p in selected]
    schedule = build_arena_schedule(pids, blocks=blocks)
    by_pid = {str(p['profile_id']): p for p in selected}

    # Resolve common lengths & repeats from tier plan across selected profiles
    tier_plans = [resolve_screening_tier(p, tier=tier) for p in selected]
    min_ctx = min(int(p.get('context_size', 36864)) for p in selected)
    lengths = tuple(sorted({L for tp in tier_plans for L in tp['prefill_lengths'] if L + decode_tokens <= min_ctx}))
    if not lengths:
        lengths = (min(4096, max(512, min_ctx - decode_tokens)),)
    warmups = tier_plans[0]['warmups']
    reps = tier_plans[0]['reps']
    model_names = sorted({Path(str(p.get('fixture') or 'unknown')).name for p in selected})
    model_label = model_names[0] if len(model_names) == 1 else ' / '.join(model_names)

    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    short_h = hashlib.sha256(json.dumps({'track': track_id, 'pids': pids, 'tier': tier, 'ts': ts}).encode()).hexdigest()[:8]
    exp_id = f'arena-{track_id}-{ts}-{short_h}'

    plan = {
        'ranked_experiment_id': exp_id,
        'track_id': track_id,
        'model': model_label,
        'allocated_ctx': min_ctx,
        'tier': tier,
        'blocks': max(1, int(blocks)),
        'lengths': list(lengths),
        'warmups': warmups,
        'reps_per_launch': reps,
        'decode_tokens': int(decode_tokens),
        'schedule': schedule,
    }
    if dry_run:
        return dict(plan, dry_run=True, arms=[])

    pf = {'ok': True, 'reasons': [], 'skipped': True}
    if not skip_preflight:
        pf = (preflight_fn or preflight_telemetry_check)()
        if not pf.get('ok'):
            raise RuntimeError('Telemetry preflight failed before arena launch: ' + '; '.join(pf.get('reasons') or ['unknown']))

    arena_dir = Path(out_dir) if out_dir else (state_dir / 'arenas' / exp_id)
    arena_dir.mkdir(parents=True, exist_ok=True)
    prompt_bank = PromptBank(state_dir / 'prompt-bank')
    runner = arm_runner or _default_arm_runner
    started_at = datetime.now(timezone.utc).isoformat()

    launch_records: list[dict[str, Any]] = []
    by_arm_launches: dict[str, list[dict[str, Any]]] = {pid: [] for pid in pids}
    for item in schedule:
        pid = item['profile_id']
        ldir = arena_dir / f"launch-{item['launch']:02d}-{pid}"
        ldir.mkdir(parents=True, exist_ok=True)
        res = runner(
            by_pid[pid],
            lengths=lengths,
            warmups=warmups,
            reps=reps,
            decode_tokens=decode_tokens,
            launch_dir=ldir,
            prompt_bank=prompt_bank,
        )
        rec = dict(item, **res)
        launch_records.append(rec)
        by_arm_launches[pid].append(rec)

    arms_summary: list[dict[str, Any]] = []
    for pid in pids:
        prof = by_pid[pid]
        runs = by_arm_launches[pid]
        statuses = [r.get('status', 'failed') for r in runs]
        if all(s == 'qualified' for s in statuses):
            agg_status = 'qualified'
        elif all(s.startswith('qualified') for s in statuses):
            agg_status = 'qualified_approx'
        elif any(s == 'reserve_exceeded' for s in statuses):
            agg_status = 'reserve_exceeded'
        else:
            agg_status = 'failed'

        agg_probes: dict[str, Any] = {}
        total_reps = 0
        for L in lengths:
            ls = str(L)
            pp_meds = [r['probes'][ls]['prefill_tok_s'] for r in runs if (r.get('probes') or {}).get(ls) and r['probes'][ls].get('prefill_tok_s') is not None]
            tg_meds = [r['probes'][ls]['decode_tok_s'] for r in runs if (r.get('probes') or {}).get(ls) and r['probes'][ls].get('decode_tok_s') is not None]
            ns = sum(int(r['probes'][ls].get('n', 0)) for r in runs if (r.get('probes') or {}).get(ls))
            if pp_meds or tg_meds:
                agg_probes[ls] = {
                    'n': ns,
                    'launches': len(pp_meds or tg_meds),
                    'prefill_tok_s': round(statistics.median(pp_meds), 2) if pp_meds else None,
                    'decode_tok_s': round(statistics.median(tg_meds), 2) if tg_meds else None,
                }
                total_reps = max(total_reps, ns)

        startups = [r['startup_s'] for r in runs if r.get('startup_s') is not None]
        peaks = [r['gpu_telemetry']['peak_used_mib'] for r in runs if (r.get('gpu_telemetry') or {}).get('peak_used_mib') is not None]
        res_classes = [r.get('residency_class') for r in runs if r.get('residency_class')]
        errs = [r.get('error') for r in runs if r.get('error')]
        arms_summary.append({
            'profile_id': pid,
            'engine': str(prof.get('watch') or prof.get('source') or pid).removeprefix('github.com/'),
            'kv_encoding': prof.get('kv_encoding') or prof.get('kv_cache_type') or 'f16',
            'os_driver_abi': prof.get('os_driver_abi') or 'linux-wsl2-rocm',
            'cohort_kind': prof.get('cohort_kind') or 'strict_same_artifact',
            'residency_class': res_classes[-1] if res_classes else 'residency_unverified',
            'status': agg_status,
            'startup_s': round(statistics.median(startups), 2) if startups else None,
            'gpu_peak_mib': round(max(peaks), 1) if peaks else None,
            'prefill_4k': (agg_probes.get('4096') or {}).get('prefill_tok_s'),
            'prefill_32k': (agg_probes.get('32768') or {}).get('prefill_tok_s'),
            'decode_4k': (agg_probes.get('4096') or {}).get('decode_tok_s'),
            'decode_32k': (agg_probes.get('32768') or {}).get('decode_tok_s'),
            'n_reps': total_reps,
            'probes': agg_probes,
            'error': errs[0] if errs else None,
        })

    payload = {
        **plan,
        'started_at': started_at,
        'completed_at': datetime.now(timezone.utc).isoformat(),
        'preflight': pf,
        'arms': arms_summary,
        'launches': launch_records,
    }
    (arena_dir / 'arena-result.json').write_text(json.dumps(payload, indent=2) + '\n')
    _render_arena_cards_and_report(arena_dir, payload)

    if update_leaderboard:
        runs_dir = state_dir / 'runs'
        arenas_dir = state_dir / 'arenas'
        reg_path = state_dir / 'noise-registry.json'
        reg = json.loads(reg_path.read_text()) if reg_path.is_file() else None
        rows = leaderboard.collect(runs_dir) if runs_dir.is_dir() else []
        arenas = leaderboard.collect_arenas(arenas_dir)
        (state_dir / 'leaderboard.json').write_text(json.dumps({'runs': rows, 'arenas': arenas}, indent=2) + '\n')
        lb_md = ROOT / 'LEADERBOARD.md'
        if lb_md.parent.is_dir():
            lb_md.write_text(leaderboard.render_markdown(rows, arenas=arenas, noise_registry=reg))
    return payload
