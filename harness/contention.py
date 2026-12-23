"""Single-GPU & display contention telemetry, VRAM preflight, and arm invalidation (stdlib only)."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from typing import Any, Callable

from harness.windows_gpu import windows_exe, windows_gpu

MIB = 1024 * 1024
DISPLAY_RESERVE_MIN_MIB = 1536.0
HEADLESS_RESERVE_MIB = 512.0
SHARED_DEMOTION_LIMIT_MIB = 64.0
FOREIGN_3D_UTIL_LIMIT_PCT = 5.0
FOREIGN_VRAM_DRIFT_WARN_MIB = 256.0
BENCHMARK_PROC_PATTERNS = ('vmmem', 'vmwp', 'wsl', 'llama-server', 'strata', 'rustingstrata', 'ollama', 'vllm', 'maya-ik2', 'tensorfold')

KV_BYTES_PER_ELEM = {
    'f32': 4.0,
    'f16': 2.0,
    'fp16': 2.0,
    'bf16': 2.0,
    'fp8': 1.0,
    'fp8_e4m3': 1.0,
    'tf_q8_head128': 132.0 / 128.0,
    'q8_0': 34.0 / 32.0,
    'ggml_q8_0': 34.0 / 32.0,
    'q4_0': 18.0 / 32.0,
    'ggml_q4_0': 18.0 / 32.0,
    'q4_1': 20.0 / 32.0,
    'ggml_q4_1': 20.0 / 32.0,
}

Runner = Callable[..., subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str], *, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _percentile(values: list[float], frac: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * frac
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _meta_int(val: Any, default: int = 0) -> int:
    if isinstance(val, (list, tuple)):
        for item in val:
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                return int(item)
        return default
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _per_layer_int(val: Any, layer_idx: int, default: int = 0) -> int:
    if isinstance(val, (list, tuple)):
        if 0 <= layer_idx < len(val):
            return _meta_int(val[layer_idx], default)
        return _meta_int(val[0], default) if val else default
    return _meta_int(val, default)


def estimate_kv_bytes(
    gguf_info: dict[str, Any],
    ctx: int,
    *,
    kv_type: str = 'f16',
    swa_ring_margin: int = 0,
) -> int:
    """Estimate KV + recurrent/shortconv cache bytes for context `ctx` from GGUF inventory metadata.

    Handles scalar and per-layer array head counts, looped logical visits (e.g. inkling2_loop),
    sliding-window attention rings, and recurrent/shortconv state buffers.
    """
    md = gguf_info.get('metadata') or {}
    arch = md.get('general.architecture', 'llama')
    block_count = _meta_int(md.get(f'{arch}.block_count'), 0)
    full_layers = list(gguf_info.get('full_attention_layers') or [])

    loop_count = max(1, _meta_int(md.get(f'{arch}.loop.count'), 1))
    loop_start = _meta_int(md.get(f'{arch}.loop.start'), 0)
    loop_end = _meta_int(md.get(f'{arch}.loop.end'), 0)
    swa_pattern = md.get(f'{arch}.attention.sliding_window_pattern')
    swa_window = _meta_int(md.get(f'{arch}.attention.sliding_window'), 0)

    if loop_count > 1 and block_count > 0 and 0 <= loop_start < loop_end <= block_count:
        visits = (
            list(range(0, loop_start))
            + list(range(loop_start, loop_end)) * loop_count
            + list(range(loop_end, block_count))
        )
    elif isinstance(swa_pattern, (list, tuple)) and swa_pattern:
        visits = list(range(len(swa_pattern)))
    elif full_layers:
        visits = list(full_layers)
    else:
        visits = list(range(block_count))

    raw_heads_kv = md.get(f'{arch}.attention.head_count_kv', md.get(f'{arch}.attention.head_count', 0))
    raw_heads_q = md.get(f'{arch}.attention.head_count', 1)
    emb = _meta_int(md.get(f'{arch}.embedding_length'), 0)
    raw_kd = md.get(f'{arch}.attention.key_length')
    raw_vd = md.get(f'{arch}.attention.value_length')
    raw_kd_swa = md.get(f'{arch}.attention.key_length_swa', raw_kd)
    raw_vd_swa = md.get(f'{arch}.attention.value_length_swa', raw_vd)
    bpe = KV_BYTES_PER_ELEM.get(kv_type.lower(), 2.0)

    total_bytes = 0.0
    for visit_idx, phys_layer in enumerate(visits):
        is_swa = False
        if isinstance(swa_pattern, (list, tuple)):
            if 0 <= phys_layer < len(swa_pattern):
                is_swa = bool(swa_pattern[phys_layer])
            elif 0 <= visit_idx < len(swa_pattern):
                is_swa = bool(swa_pattern[visit_idx])
        heads_q = max(1, _per_layer_int(raw_heads_q, phys_layer, 1))
        heads_kv = _per_layer_int(raw_heads_kv, phys_layer, 0)
        default_dim = emb // heads_q if emb else 0
        kd = _per_layer_int(raw_kd_swa if is_swa else raw_kd, phys_layer, default_dim)
        vd = _per_layer_int(raw_vd_swa if is_swa else raw_vd, phys_layer, kd)
        eff_ctx = min(ctx, swa_window + max(0, swa_ring_margin)) if (is_swa and swa_window > 0) else ctx
        total_bytes += heads_kv * (kd + vd) * bpe * eff_ctx

    # Add shortconv / SSM recurrent state buffers when declared in metadata.
    l_cache = _meta_int(md.get(f'{arch}.shortconv.l_cache'), 0)
    if l_cache > 0 and emb > 0:
        total_bytes += len(visits) * emb * l_cache * 4.0
    ssm_state = _meta_int(md.get(f'{arch}.ssm.state_size'), 0)
    ssm_inner = _meta_int(md.get(f'{arch}.ssm.inner_size'), 0)
    ssm_conv = _meta_int(md.get(f'{arch}.ssm.conv_kernel'), 0)
    if ssm_state > 0 and ssm_inner > 0 and block_count > 0:
        recurrent_layers = max(0, block_count - len(full_layers)) if full_layers else block_count
        total_bytes += recurrent_layers * (ssm_inner * ssm_state + ssm_inner * max(0, ssm_conv - 1)) * 4.0

    return int(total_bytes)


def compute_reserve_mib(*, is_display: bool, foreign_peak_mib: float = 0.0) -> float:
    if not is_display:
        return HEADLESS_RESERVE_MIB
    return max(DISPLAY_RESERVE_MIN_MIB, foreign_peak_mib * 1.5)


def is_benchmark_process(proc_name: str) -> bool:
    low = (proc_name or '').lower()
    return any(tok in low for tok in BENCHMARK_PROC_PATTERNS)


def parse_wddm_counter_json(
    raw_json: str,
    *,
    pid_names: dict[int, str] | None = None,
    adapter_luid: str | None = None,
    bench_pids: set[int] | None = None,
) -> dict[str, Any]:
    """Parse PowerShell Get-Counter JSON payload into benchmark vs foreign GPU usage.

    Expected shape: list of {"Path": "...\\gpu process memory(pid_1234_...)\\dedicated usage", "CookedValue": float}
    or {"CounterSamples": [...]}. When `adapter_luid` is provided, counters from other GPUs are ignored.
    Missing or non-finite CookedValues are never silently treated as valid zeros.
    """
    pid_names = pid_names or {}
    luid_filter = adapter_luid.lower() if adapter_luid else None
    luid_prefix = luid_filter.removesuffix('_phys_0') if luid_filter else None
    data = json.loads(raw_json)
    samples = data.get('CounterSamples', data) if isinstance(data, dict) else data
    if not isinstance(samples, list):
        samples = [samples]

    dedicated_by_pid: dict[int, float] = defaultdict(float)
    shared_by_pid: dict[int, float] = defaultdict(float)
    util3d_by_pid: dict[int, float] = defaultdict(float)
    adapter_dedicated_bytes = 0.0
    has_adapter_dedicated = False
    has_process_dedicated = False
    has_process_shared = False
    malformed_values = 0

    for item in samples:
        if not isinstance(item, dict):
            continue
        path = str(item.get('Path') or '').lower()
        if luid_prefix and luid_prefix not in path:
            continue
        raw_val = item.get('CookedValue')
        if raw_val is None or isinstance(raw_val, bool):
            malformed_values += 1
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            malformed_values += 1
            continue
        if not math.isfinite(val):
            malformed_values += 1
            continue
        if 'gpu adapter memory' in path and 'dedicated usage' in path:
            adapter_dedicated_bytes += val
            has_adapter_dedicated = True
            continue
        m_pid = re.search(r'pid_(\d+)', path)
        if not m_pid:
            continue
        pid = int(m_pid.group(1))
        if 'gpu process memory' in path:
            if 'dedicated usage' in path:
                dedicated_by_pid[pid] += val
                has_process_dedicated = True
            elif 'shared usage' in path:
                shared_by_pid[pid] += val
                has_process_shared = True
        elif 'gpu engine' in path and 'utilization percentage' in path:
            if 'engtype_3d' in path or 'engtype_videodecode' in path or 'engtype_copy' in path:
                util3d_by_pid[pid] += val

    foreign_vram_by_process: list[dict[str, Any]] = []
    foreign_dedicated_mib = 0.0
    foreign_3d_util = 0.0
    bench_dedicated_mib = 0.0
    bench_shared_mib = 0.0
    has_bench_shared = False

    all_pids = set(dedicated_by_pid) | set(shared_by_pid) | set(util3d_by_pid)
    for pid in sorted(all_pids):
        name = pid_names.get(pid, f'pid_{pid}')
        ded_mib = dedicated_by_pid.get(pid, 0.0) / MIB
        shr_mib = shared_by_pid.get(pid, 0.0) / MIB
        util = util3d_by_pid.get(pid, 0.0)
        is_bench = (pid in bench_pids) if bench_pids is not None else is_benchmark_process(name)
        if is_bench:
            bench_dedicated_mib += ded_mib
            if pid in shared_by_pid:
                bench_shared_mib += shr_mib
                has_bench_shared = True
        else:
            foreign_dedicated_mib += ded_mib
            # PID 4 ('System') reports Windows dxgkrnl kernel queue activity for WSL2 /dev/dxg;
            # do not count kernel driver overhead as foreign 3D application contention.
            if pid != 4 and name.lower() != 'system':
                foreign_3d_util += util
            if ded_mib >= 1.0 or util >= 0.5:
                foreign_vram_by_process.append({
                    'pid': pid,
                    'name': name,
                    'dedicated_mib': round(ded_mib, 2),
                    'shared_mib': round(shr_mib, 2),
                    'util_pct': round(util, 2),
                })

    foreign_vram_by_process.sort(key=lambda r: r['dedicated_mib'], reverse=True)
    valid_memory_sample = bool(has_adapter_dedicated and has_bench_shared)
    return {
        'time': time.time(),
        'adapter_luid': adapter_luid,
        'adapter_dedicated_mib': round(adapter_dedicated_bytes / MIB, 2) if has_adapter_dedicated else None,
        'foreign_dedicated_mib': round(foreign_dedicated_mib, 2),
        'foreign_3d_util_pct': round(foreign_3d_util, 2),
        'bench_dedicated_mib': round(bench_dedicated_mib, 2),
        'bench_shared_mib': round(bench_shared_mib, 2) if has_bench_shared else None,
        'has_adapter_dedicated': has_adapter_dedicated,
        'has_process_dedicated': has_process_dedicated,
        'has_process_shared': has_process_shared,
        'has_bench_shared': has_bench_shared,
        'valid_memory_sample': valid_memory_sample,
        'malformed_values': malformed_values,
        'foreign_vram_by_process': foreign_vram_by_process,
    }


def count_tdr_events(
    *,
    runner: Runner | None = None,
    raw_output: str | None = None,
) -> list[str]:
    """Return list of TDR EventID 4101 timestamps/fingerprints from Windows System log."""
    if raw_output is None:
        run = runner or _default_runner
        cmd = [
            windows_exe('wevtutil.exe'), 'qe', 'System',
            '/q:*[System[(EventID=4101)]]', '/f:text', '/rd:true', '/c:5',
        ]
        try:
            proc = run(cmd, timeout=10.0)
            if proc.returncode != 0:
                return []
            raw_output = proc.stdout or ''
        except (OSError, subprocess.SubprocessError):
            return []
    events = re.findall(r'Date:\s*([^\r\n]+)', raw_output)
    return [e.strip() for e in events]


def sample_linux_fdinfo(proc_root: str | Path = '/proc') -> list[dict[str, Any]]:
    """Read per-process drm-memory-vram from Linux /proc/*/fdinfo/*."""
    root = Path(proc_root)
    by_pid: dict[int, float] = defaultdict(float)
    names: dict[int, str] = {}
    if not root.is_dir():
        return []
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        fdinfo = entry / 'fdinfo'
        if not fdinfo.is_dir():
            continue
        seen_client_ids: set[str] = set()
        try:
            for fd in fdinfo.iterdir():
                try:
                    txt = fd.read_text(errors='ignore')
                except OSError:
                    continue
                if 'drm-memory-vram:' not in txt:
                    continue
                cid_m = re.search(r'drm-client-id:\s*(\S+)', txt)
                if cid_m:
                    if cid_m.group(1) in seen_client_ids:
                        continue
                    seen_client_ids.add(cid_m.group(1))
                m = re.search(r'drm-memory-vram:\s*(\d+)\s*(KiB|MiB|B)', txt)
                if m:
                    val = float(m.group(1))
                    unit = m.group(2)
                    mib = val / 1024.0 if unit == 'KiB' else (val if unit == 'MiB' else val / MIB)
                    by_pid[pid] += mib
        except OSError:
            continue
        if pid in by_pid:
            try:
                names[pid] = (entry / 'comm').read_text().strip()
            except OSError:
                names[pid] = f'pid_{pid}'
    rows = [
        {'pid': pid, 'name': names.get(pid, f'pid_{pid}'), 'dedicated_mib': round(mib, 2)}
        for pid, mib in by_pid.items()
        if mib >= 1.0
    ]
    rows.sort(key=lambda r: r['dedicated_mib'], reverse=True)
    return rows


def sample_linux_sysfs_gpu(drm_root: str | Path = '/sys/class/drm') -> dict[str, Any]:
    """Read AMD sysfs VRAM/busy/clock/hwmon metrics when present."""
    root = Path(drm_root)
    if not root.is_dir():
        return {}
    for card in sorted(root.glob('card*/device')):
        vram_used = card / 'mem_info_vram_used'
        vram_total = card / 'mem_info_vram_total'
        if not (vram_used.is_file() and vram_total.is_file()):
            continue
        out: dict[str, Any] = {'card': card.parent.name}
        try:
            used_b = int(vram_used.read_text().strip())
            tot_b = int(vram_total.read_text().strip())
            out['vram_used_mib'] = round(used_b / MIB, 2)
            out['vram_total_mib'] = round(tot_b / MIB, 2)
            out['vram_free_mib'] = round(max(0, tot_b - used_b) / MIB, 2)
        except (OSError, ValueError):
            pass
        busy = card / 'gpu_busy_percent'
        if busy.is_file():
            try:
                out['gpu_busy_pct'] = float(busy.read_text().strip())
            except (OSError, ValueError):
                pass
        sclk = card / 'pp_dpm_sclk'
        if sclk.is_file():
            try:
                active = next((ln.strip() for ln in sclk.read_text().splitlines() if '*' in ln), None)
                if active:
                    out['sclk'] = active
            except OSError:
                pass
        for hwmon in sorted((card / 'hwmon').glob('hwmon*')) if (card / 'hwmon').is_dir() else []:
            temp = hwmon / 'temp1_input'
            if temp.is_file():
                try:
                    out['temp_c'] = round(int(temp.read_text().strip()) / 1000.0, 1)
                except (OSError, ValueError):
                    pass
            pwr = hwmon / 'power1_average'
            if pwr.is_file():
                try:
                    out['power_w'] = round(int(pwr.read_text().strip()) / 1e6, 1)
                except (OSError, ValueError):
                    pass
        return out
    return {}


def sample_nvidia_smi(*, runner: Runner | None = None) -> dict[str, Any]:
    run = runner or _default_runner
    try:
        proc = run(
            [
                'nvidia-smi',
                '--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw',
                '--format=csv,noheader,nounits',
            ],
            timeout=10.0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(',')]
        if len(parts) < 6:
            return {}
        return {
            'vram_used_mib': float(parts[0]),
            'vram_free_mib': float(parts[1]),
            'vram_total_mib': float(parts[2]),
            'gpu_busy_pct': float(parts[3]),
            'temp_c': float(parts[4]),
            'power_w': float(parts[5]) if parts[5].replace('.', '', 1).isdigit() else None,
        }
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def preflight_vram_check(
    *,
    vram_total_mib: float,
    vram_free_mib: float,
    model_bytes: int,
    kv_bytes: int,
    is_display: bool = True,
    foreign_vram_by_process: list[dict[str, Any]] | None = None,
    foreign_peak_mib: float | None = None,
    daily_driver: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether GPU VRAM fits model + KV(ctx) + display/headless reserve."""
    procs = list(foreign_vram_by_process or [])
    if foreign_peak_mib is None:
        foreign_peak_mib = sum(float(p.get('dedicated_mib', 0.0)) for p in procs)
    reserve_mib = compute_reserve_mib(is_display=is_display, foreign_peak_mib=foreign_peak_mib)
    need_mib = (model_bytes + kv_bytes) / MIB
    required_mib = need_mib + reserve_mib
    ok = vram_free_mib >= required_mib

    reason = 'ok'
    if not ok:
        top = ', '.join(
            f"{p.get('name', '?')} ({p.get('dedicated_mib', 0):.0f} MiB)"
            for p in procs[:5]
        )
        holder_note = f' Active foreign VRAM holders: {top}.' if top else ''
        reason = (
            f'Insufficient free VRAM: {vram_free_mib:.0f} MiB free < '
            f'{required_mib:.0f} MiB required ({need_mib:.0f} MiB model+KV + {reserve_mib:.0f} MiB reserve).'
            + holder_note
        )
    return {
        'vram_total': round(vram_total_mib, 2),
        'vram_free': round(vram_free_mib, 2),
        'foreign_vram_by_process': procs,
        'need_vram_estimate': round(need_mib, 2),
        'reserve_mib': round(reserve_mib, 2),
        'daily_driver': daily_driver or {'detected': False, 'identity': None, 'action': 'none'},
        'decision': 'allow' if ok else 'refuse',
        'reason': reason,
    }


def evaluate_arm_contention(
    samples: list[dict[str, Any]],
    *,
    tdr_events_delta: int = 0,
    power_plan_changed: bool = False,
    sentinel_drift_pct: float = 0.0,
    sentinel_sigma_pct: float = 1.5,
    cpu_load_samples: list[float] | None = None,
    vram_total_mib: float | None = None,
    is_display: bool = True,
    idle_bench_shared_mib: float | None = None,
    require_telemetry: bool = False,
) -> dict[str, Any]:
    """Summarize and validate one arm's contention telemetry against fixed invalidation thresholds."""
    foreign_vrams = [
        float(s['foreign_dedicated_mib'])
        for s in samples
        if s.get('foreign_dedicated_mib') is not None and math.isfinite(float(s['foreign_dedicated_mib']))
    ]
    foreign_utils = [
        float(s['foreign_3d_util_pct'])
        for s in samples
        if s.get('foreign_3d_util_pct') is not None and math.isfinite(float(s['foreign_3d_util_pct']))
    ]
    valid_shared: list[float] = []
    valid_loaded_shared: list[float] = []
    bench_dedicated_vals: list[float] = []
    adapter_dedicated: list[float] = []
    for s in samples:
        has_flag = 'valid_memory_sample' in s
        raw_shr = s.get('bench_shared_mib')
        raw_bd = s.get('bench_dedicated_mib')
        if raw_bd is not None and math.isfinite(float(raw_bd)):
            bench_dedicated_vals.append(float(raw_bd))
        if raw_shr is not None and math.isfinite(float(raw_shr)):
            if (not has_flag) or bool(s.get('valid_memory_sample')):
                valid_shared.append(float(raw_shr))
        raw_ad = s.get('adapter_dedicated_mib', s.get('vram_used_mib'))
        if raw_ad is not None and math.isfinite(float(raw_ad)):
            adapter_dedicated.append(float(raw_ad))

    peak_bench_ded = max(bench_dedicated_vals) if bench_dedicated_vals else 0.0
    if peak_bench_ded >= 512.0:
        for s in samples:
            has_flag = 'valid_memory_sample' in s
            raw_shr = s.get('bench_shared_mib')
            raw_bd = s.get('bench_dedicated_mib')
            if (
                raw_shr is not None and math.isfinite(float(raw_shr))
                and raw_bd is not None and math.isfinite(float(raw_bd))
                and float(raw_bd) >= 0.98 * peak_bench_ded
                and ((not has_flag) or bool(s.get('valid_memory_sample')))
            ):
                valid_loaded_shared.append(float(raw_shr))

    foreign_vram_max = max(foreign_vrams) if foreign_vrams else 0.0
    foreign_vram_med = statistics.median(foreign_vrams) if foreign_vrams else 0.0
    foreign_3d_p95 = _percentile(foreign_utils, 0.95) if foreign_utils else 0.0
    if idle_bench_shared_mib is not None and valid_shared:
        shared_growth_val: float | None = max(valid_shared) - float(idle_bench_shared_mib)
        telemetry_valid = True
    elif len(valid_loaded_shared) >= 6:
        # Measure sustained post-load shared growth (p95 - steady[0], skipping the first 2
        # compute-buffer allocation samples) so ROCm /dev/dxg startup staging rings and single-sample
        # teardown spikes do not false-trip WDDM demotion while sustained demotion still fails.
        steady = valid_loaded_shared[2:]
        shared_growth_val = max(0.0, _percentile(steady, 0.95) - steady[0])
        telemetry_valid = True
    elif len(valid_loaded_shared) >= 3:
        shared_growth_val = max(valid_loaded_shared) - valid_loaded_shared[0]
        telemetry_valid = True
    elif len(valid_shared) >= 2:
        shared_growth_val = max(valid_shared) - valid_shared[0]
        telemetry_valid = True
    else:
        shared_growth_val = None
        telemetry_valid = False
    shared_growth = shared_growth_val if shared_growth_val is not None else 0.0
    adapter_peak = max(adapter_dedicated) if adapter_dedicated else None
    cpu_p95 = _percentile(cpu_load_samples or [], 0.95) if cpu_load_samples else 0.0

    invalid_reasons: list[str] = []
    if tdr_events_delta > 0:
        invalid_reasons.append(f'TDR EventID 4101 fired ({tdr_events_delta} event(s))')
    if shared_growth_val is not None and shared_growth_val > SHARED_DEMOTION_LIMIT_MIB:
        invalid_reasons.append(
            f'WDDM VRAM demotion detected: benchmark shared memory grew by {shared_growth_val:.1f} MiB '
            f'(limit {SHARED_DEMOTION_LIMIT_MIB:.0f} MiB)'
        )
    if vram_total_mib is not None and adapter_peak is not None:
        reserve_mib = compute_reserve_mib(is_display=is_display, foreign_peak_mib=foreign_vram_max)
        ceiling_mib = float(vram_total_mib) - reserve_mib
        if adapter_peak > ceiling_mib:
            invalid_reasons.append(
                f'Adapter dedicated VRAM peak {adapter_peak:.1f} MiB exceeded reserve ceiling '
                f'{ceiling_mib:.1f} MiB ({vram_total_mib:.0f} total - {reserve_mib:.0f} reserve)'
            )
    if foreign_3d_p95 > FOREIGN_3D_UTIL_LIMIT_PCT:
        invalid_reasons.append(
            f'Foreign GPU 3D utilization p95 {foreign_3d_p95:.1f}% exceeded {FOREIGN_3D_UTIL_LIMIT_PCT:.0f}%'
        )
    if sentinel_drift_pct > 2.0 * max(sentinel_sigma_pct, 0.5):
        invalid_reasons.append(
            f'Within-arm sentinel drift {sentinel_drift_pct:.2f}% exceeded 2*sigma ({2.0 * max(sentinel_sigma_pct, 0.5):.2f}%)'
        )
    if power_plan_changed:
        invalid_reasons.append('Windows power plan changed during arm')
    if require_telemetry and not telemetry_valid:
        invalid_reasons.append(
            f'Insufficient valid GPU memory telemetry ({len(valid_shared)} valid sample(s); residency_unverified)'
        )

    return {
        'foreign_vram_max': round(foreign_vram_max, 2),
        'foreign_vram_median': round(foreign_vram_med, 2),
        'foreign_3d_util_p95': round(foreign_3d_p95, 2),
        'bench_shared_usage_growth': round(shared_growth, 2),
        'adapter_dedicated_peak_mib': round(adapter_peak, 2) if adapter_peak is not None else None,
        'valid_memory_samples': len(valid_shared),
        'telemetry_valid': telemetry_valid,
        'residency_telemetry_status': 'verified' if telemetry_valid else 'residency_unverified',
        'tdr_events': int(tdr_events_delta),
        'power_plan_changed': bool(power_plan_changed),
        'cpu_load_p95': round(cpu_p95, 2),
        'sentinel_drift_pct': round(sentinel_drift_pct, 3),
        'invalid': bool(invalid_reasons),
        'invalid_reasons': invalid_reasons,
    }


def evaluate_run_contention(per_arm: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-arm contention records and add cross-arm foreign VRAM drift warnings."""
    warnings: list[str] = []
    for arm in per_arm:
        if arm.get('n_samples') == 0 or arm.get('errors'):
            warnings.append(f"Launch {arm.get('launch')}: incomplete GPU telemetry {arm.get('errors', [])}")
        warnings.extend(arm.get('invalid_reasons', []))
    if len(per_arm) >= 2:
        vrams = [float(a.get('foreign_vram_max', 0.0)) for a in per_arm]
        drift = max(vrams) - min(vrams)
        if drift > FOREIGN_VRAM_DRIFT_WARN_MIB:
            warnings.append(
                f'Foreign VRAM changed by {drift:.0f} MiB across arms '
                f'(warning threshold {FOREIGN_VRAM_DRIFT_WARN_MIB:.0f} MiB)'
            )
    any_invalid = any(bool(a.get('invalid')) for a in per_arm)
    return {
        'per_arm': per_arm,
        'warnings': warnings,
        'invalid': any_invalid,
    }


def should_rerun_invalid_arm(attempts_so_far: int, *, max_reruns: int = 2) -> bool:
    return attempts_so_far <= max_reruns


def sample_macos_memory(*, runner: Runner | None = None) -> dict[str, Any]:
    """Read macOS unified memory availability and thermal speed limit via vm_stat/sysctl/pmset."""
    run = runner or _default_runner
    out: dict[str, Any] = {}
    try:
        mem_p = run(['sysctl', '-n', 'hw.memsize'], timeout=5.0)
        vm_p = run(['vm_stat'], timeout=5.0)
        if mem_p.returncode == 0 and vm_p.returncode == 0 and mem_p.stdout.strip().isdigit():
            tot_b = int(mem_p.stdout.strip())
            vm_txt = vm_p.stdout
            ps_m = re.search(r'page size of (\d+) bytes', vm_txt)
            page_sz = int(ps_m.group(1)) if ps_m else 16384
            pages: dict[str, int] = {}
            for ln in vm_txt.splitlines():
                if ':' in ln:
                    k, v = ln.split(':', 1)
                    num = v.strip().rstrip('.')
                    if num.isdigit():
                        pages[k.strip().lower()] = int(num)
            free_pages = pages.get('pages free', 0) + pages.get('pages inactive', 0) + pages.get('pages speculative', 0)
            wired_pages = pages.get('pages wired down', 0)
            tot_mib = round(tot_b / MIB, 2)
            free_mib = round((free_pages * page_sz) / MIB, 2)
            out.update(
                vram_total_mib=tot_mib,
                vram_free_mib=free_mib,
                vram_used_mib=round(max(0.0, tot_mib - free_mib), 2),
                wired_mib=round((wired_pages * page_sz) / MIB, 2),
                unified_memory=True,
            )
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        th_p = run(['pmset', '-g', 'therm'], timeout=5.0)
        if th_p.returncode == 0:
            m = re.search(r'CPU_Speed_Limit\s*=\s*(\d+)', th_p.stdout)
            if m:
                out['cpu_speed_limit_pct'] = int(m.group(1))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return out


class WslContentionSampler:
    """Persistent PowerShell WDDM counter loop for WSL (injectable Popen for tests)."""

    PS_SCRIPT = (
        '$paths = @('
        "'\\GPU Process Memory(*)\\Dedicated Usage',"
        "'\\GPU Process Memory(*)\\Shared Usage',"
        "'\\GPU Engine(*)\\Utilization Percentage',"
        "'\\GPU Adapter Memory(*)\\Dedicated Usage');"
        'while ($true) {'
        '  $procs = @{}; Get-Process | ForEach-Object { $procs[[string]$_.Id] = $_.ProcessName };'
        '  $c = (Get-Counter -Counter $paths -ErrorAction SilentlyContinue).CounterSamples |'
        '       Select-Object Path, CookedValue;'
        '  @{procs=$procs; CounterSamples=$c} | ConvertTo-Json -Compress -Depth 4;'
        '  Start-Sleep -Seconds 2'
        '}'
    )

    def __init__(
        self,
        *,
        popen_fn: Callable[..., Any] | None = None,
        adapter_luid: str | None = None,
        bench_pids: set[int] | None = None,
    ):
        self._popen = popen_fn or subprocess.Popen
        self._proc: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.adapter_luid = adapter_luid
        if self.adapter_luid is None and popen_fn is None:
            card = windows_gpu()
            if card and card.get('luid'):
                self.adapter_luid = str(card['luid'])
        self.bench_pids = set(bench_pids) if bench_pids is not None else None
        self.samples: list[dict[str, Any]] = []
        self.errors: list[str] = []

    def start(self) -> None:
        self._proc = self._popen(
            [windows_exe('powershell.exe'), '-NoProfile', '-NonInteractive', '-Command', self.PS_SCRIPT],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        if not self._proc or not self._proc.stdout:
            return
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                procs = {int(k): str(v) for k, v in (raw.get('procs') or {}).items() if str(k).isdigit()}
                if not raw.get('CounterSamples'):
                    raise ValueError('No WDDM counters')
                self.samples.append(
                    parse_wddm_counter_json(
                        json.dumps(raw),
                        pid_names=procs,
                        adapter_luid=self.adapter_luid,
                        bench_pids=self.bench_pids,
                    )
                )
            except (ValueError, KeyError, TypeError) as exc:
                self.errors.append(str(exc))

    def stop(self) -> list[dict[str, Any]]:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=3)
        return list(self.samples)


WindowsContentionSampler = WslContentionSampler


def device_memory():
    from harness.environment import detect_platform
    platform = detect_platform()
    if platform in ('windows', 'wsl'):
        if card := windows_gpu():
            return {'vram_' + k: v for k, v in card.items() if k.endswith('_mib')}
    if platform == 'darwin':
        return sample_macos_memory()
    if platform == 'linux-amd':
        return sample_linux_sysfs_gpu()
    return sample_nvidia_smi()


class ArmMonitor:
    """Measure one launch. Keep missing telemetry distinct from idle hardware."""

    def __init__(self):
        from harness.environment import detect_platform
        self.platform = detect_platform()
        self.windows = self.platform in ('windows', 'wsl')
        self.rows = []
        self.errors = []
        self.done = threading.Event()
        self.sampler = None

    def _poll(self):
        while not self.done.is_set():
            try:
                row = device_memory()
                if self.platform == 'linux-amd':
                    foreign = [p for p in sample_linux_fdinfo() if not is_benchmark_process(p['name'])]
                    if foreign or row:
                        row.update(foreign_vram_by_process=foreign,
                                   foreign_dedicated_mib=sum(p['dedicated_mib'] for p in foreign))
                if row:
                    self.rows.append(dict(row, time=time.time()))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                self.errors.append(str(exc))
            self.done.wait(2)

    def __enter__(self):
        if self.windows:
            self.events = set(count_tdr_events())
            self.sampler = WslContentionSampler()
            try:
                self.sampler.start()
            except OSError as exc:
                self.errors.append(str(exc))
        else:
            self.thread = threading.Thread(target=self._poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.delta = 0
        if self.windows:
            self.rows = self.sampler.stop()
            self.errors.extend(self.sampler.errors)
            self.delta = len(set(count_tdr_events()) - self.events)
        else:
            self.thread.join(timeout=12)

    def report(self, item, drift=0):
        report = evaluate_arm_contention(self.rows, tdr_events_delta=self.delta, sentinel_drift_pct=drift)
        report.update(item, n_samples=len(self.rows), errors=self.errors, samples=self.rows)
        if any(s.get('cpu_speed_limit_pct', 100) is not None and s.get('cpu_speed_limit_pct', 100) < 100
               for s in self.rows):
            report['invalid'] = True
            report['invalid_reasons'].append('macOS reported thermal throttling')
        return report


def preflight_telemetry_check(
    *,
    is_display: bool = True,
    min_free_mib: float = 1024.0,
    max_foreign_3d_pct: float = FOREIGN_3D_UTIL_LIMIT_PCT,
    sample_wait_s: float = 5.0,
    platform_kind: str | None = None,
    gpu_probe_fn: Callable[[], dict[str, Any] | None] | None = None,
    wddm_samples_fn: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Fast (~5-10s) live telemetry & contention gate before starting a long GPU run.

    Fails fast if the target GPU cannot be resolved, WDDM counters return no finite dedicated
    memory sample, foreign 3D utilization exceeds `max_foreign_3d_pct`, or idle VRAM free space
    cannot satisfy `min_free_mib + display_reserve`.
    """
    from harness.environment import detect_platform

    plat = platform_kind or detect_platform()
    reasons: list[str] = []
    adapter_luid: str | None = None
    adapter_name: str | None = None
    total_mib: float | None = None
    free_mib: float | None = None
    used_mib: float | None = None
    foreign_3d_max = 0.0
    foreign_vram_max = 0.0
    n_wddm_samples = 0

    if plat in ('windows', 'wsl'):
        card = (gpu_probe_fn or windows_gpu)()
        if not card or card.get('total_mib') is None:
            reasons.append('Unable to resolve target Windows/WSL GPU adapter via windows_gpu()')
        else:
            adapter_luid = card.get('luid')
            adapter_name = card.get('name')
            total_mib = float(card['total_mib'])
            used_mib = float(card.get('used_mib', 0.0))
            free_mib = float(card.get('free_mib', max(0.0, total_mib - used_mib)))

        samples: list[dict[str, Any]] = []
        if wddm_samples_fn is not None:
            samples = list(wddm_samples_fn())
        else:
            sampler = WslContentionSampler(adapter_luid=adapter_luid)
            try:
                sampler.start()
                deadline = time.monotonic() + max(2.0, float(sample_wait_s))
                while time.monotonic() < deadline and len(sampler.samples) < 2:
                    time.sleep(0.25)
                samples = sampler.stop()
            except OSError as exc:
                reasons.append(f'WDDM telemetry sampler failed to start: {exc}')

        n_wddm_samples = len(samples)
        if not samples:
            reasons.append('WDDM preflight collected zero counter samples')
        else:
            if not any(s.get('has_adapter_dedicated') or s.get('adapter_dedicated_mib') is not None for s in samples):
                reasons.append('WDDM preflight returned no finite adapter dedicated VRAM counter')
            utils = [
                float(s['foreign_3d_util_pct'])
                for s in samples
                if s.get('foreign_3d_util_pct') is not None and math.isfinite(float(s['foreign_3d_util_pct']))
            ]
            fvrams = [
                float(s['foreign_dedicated_mib'])
                for s in samples
                if s.get('foreign_dedicated_mib') is not None and math.isfinite(float(s['foreign_dedicated_mib']))
            ]
            foreign_3d_max = max(utils) if utils else 0.0
            foreign_vram_max = max(fvrams) if fvrams else 0.0
            if foreign_3d_max > max_foreign_3d_pct:
                reasons.append(
                    f'Foreign GPU 3D utilization {foreign_3d_max:.1f}% exceeded preflight limit {max_foreign_3d_pct:.1f}%'
                )
    else:
        mem = (gpu_probe_fn or device_memory)() or {}
        total_mib = float(mem['vram_total_mib']) if mem.get('vram_total_mib') is not None else None
        free_mib = float(mem['vram_free_mib']) if mem.get('vram_free_mib') is not None else None
        used_mib = float(mem['vram_used_mib']) if mem.get('vram_used_mib') is not None else None
        if total_mib is None or free_mib is None:
            reasons.append(f'Unable to read GPU VRAM telemetry on platform {plat}')

    reserve_mib = compute_reserve_mib(
        is_display=is_display,
        foreign_peak_mib=foreign_vram_max or (used_mib or 0.0),
    )
    if free_mib is not None and free_mib < (min_free_mib + reserve_mib):
        reasons.append(
            f'Insufficient idle GPU VRAM headroom: {free_mib:.0f} MiB free < '
            f'{min_free_mib + reserve_mib:.0f} MiB ({min_free_mib:.0f} MiB min + {reserve_mib:.0f} MiB reserve)'
        )

    return {
        'ok': not reasons,
        'reasons': reasons,
        'platform': plat,
        'adapter_name': adapter_name,
        'adapter_luid': adapter_luid,
        'total_mib': round(total_mib, 2) if total_mib is not None else None,
        'used_mib': round(used_mib, 2) if used_mib is not None else None,
        'free_mib': round(free_mib, 2) if free_mib is not None else None,
        'reserve_mib': round(reserve_mib, 2),
        'foreign_vram_max_mib': round(foreign_vram_max, 2),
        'foreign_3d_util_max_pct': round(foreign_3d_max, 2),
        'n_wddm_samples': n_wddm_samples,
    }
