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
    if 'strata-engine.py' in cmd:
        return 'strata'
    if 'ollama-engine.py' in cmd:
        return 'ollama'
    if 'rustingstrata-engine.py' in cmd:
        return 'rustingstrata'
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

    cols = [a['profile_id'] for a in arms]
    def _m(arm, L, key):
        p = (arm.get('probes') or {}).get(str(L))
        return p.get(key) if p else None
    def _n(arm, L):
        p = (arm.get('probes') or {}).get(str(L))
        return p.get('n') if p else None

    # Overview card
    ov_rows = [
        benchmark_card.row(
            a['profile_id'],
            [
                _SL.get(a['status'], a['status']),
                _RL.get(a.get('residency_class'), 'unverified'),
                a.get('gpu_peak_mib'),
                a.get('prefill_32k') if a.get('prefill_32k') is not None else a.get('prefill_4k'),
                a.get('decode_32k') if a.get('decode_32k') is not None else a.get('decode_4k'),
            ],
            note=f"{a.get('kv_encoding', 'f16')} KV · {a.get('os_driver_abi', 'unknown')} · blocks={payload['blocks']}",
        )
        for a in arms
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
                    cols,
                    [benchmark_card.row(f'{L:,} tok', [_m(a, L, 'prefill_tok_s') for a in arms],
                                        counts=[_n(a, L) for a in arms]) for L in lengths],
                    digits=1,
                ),
                'axis': 'POPULATED INPUT',
            },
            {
                **benchmark_card.table(
                    'Decode throughput', f'tok/s · {payload["decode_tokens"]}-token post-prefill decode',
                    cols,
                    [benchmark_card.row(f'{L:,} tok', [_m(a, L, 'decode_tok_s') for a in arms],
                                        counts=[_n(a, L) for a in arms]) for L in lengths],
                    digits=2,
                ),
                'axis': 'POPULATED INPUT',
            },
            {
                **benchmark_card.table(
                    'Startup, VRAM & Residency', 'Median launch startup (s), max peak VRAM (MiB), observed residency & status',
                    cols,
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
        '| Populated Input | ' + ' | '.join(cols) + ' |',
        '|---|' + '|'.join(['---'] * len(cols)) + '|',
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
