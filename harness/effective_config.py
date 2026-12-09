"""Capture and compare effective inference server configuration across arms."""

from __future__ import annotations

import re
from typing import Any

EFFECTIVE_KEYS = (
    'n_ctx',
    'n_ctx_per_slot',
    'n_parallel',
    'n_batch',
    'n_ubatch',
    'flash_attn',
    'type_k',
    'type_v',
    'n_gpu_layers_offloaded',
    'threads',
    'kv_unified',
    'swa_full',
    'cache_reuse',
    'ctx_shift',
    'spec_type',
    'spec_draft',
)


def _first_match(pattern: str, text: str, flags: int = re.IGNORECASE) -> re.Match[str] | None:
    return re.search(pattern, text, flags)


def _parse_bool(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in {'1', 'true', 'on', 'yes', 'enabled'}:
            return True
        if low in {'0', 'false', 'off', 'no', 'disabled'}:
            return False
    return None


def _parse_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        m = re.search(r'-?\d+', raw)
        if m:
            return int(m.group(0))
    return None


def parse_effective_config(
    props: dict[str, Any] | None = None,
    startup_log: str = '',
    requested_args: list[str] | None = None,
) -> dict[str, Any]:
    """Extract effective server configuration from /props JSON and startup log text."""
    props = props or {}
    log = startup_log or ''
    gen = props.get('default_generation_settings') or {}
    params = gen.get('params') or {}

    eff: dict[str, Any] = {k: None for k in EFFECTIVE_KEYS}

    # n_ctx / n_ctx_per_slot / n_parallel
    eff['n_ctx_per_slot'] = _parse_int(gen.get('n_ctx'))
    eff['n_parallel'] = _parse_int(props.get('total_slots'))
    if m := _first_match(r'llama_context:\s*n_ctx\s*=\s*(\d+)', log):
        eff['n_ctx'] = int(m.group(1))
    elif m := _first_match(r'n_ctx_per_seq\s*\((\d+)\)', log):
        eff['n_ctx_per_slot'] = eff['n_ctx_per_slot'] or int(m.group(1))
    if eff['n_ctx'] is None and eff['n_ctx_per_slot'] is not None:
        eff['n_ctx'] = eff['n_ctx_per_slot'] * (eff['n_parallel'] or 1)
    if eff['n_ctx_per_slot'] is None and eff['n_ctx'] is not None:
        eff['n_ctx_per_slot'] = eff['n_ctx'] // max(1, eff['n_parallel'] or 1)

    # batch / ubatch
    if m := _first_match(r'llama_context:\s*n_batch\s*=\s*(\d+)', log):
        eff['n_batch'] = int(m.group(1))
    elif m := _first_match(r'\bn_batch\s*=\s*(\d+)', log):
        eff['n_batch'] = int(m.group(1))
    if m := _first_match(r'llama_context:\s*n_ubatch\s*=\s*(\d+)', log):
        eff['n_ubatch'] = int(m.group(1))
    elif m := _first_match(r'\bn_ubatch\s*=\s*(\d+)', log):
        eff['n_ubatch'] = int(m.group(1))

    # flash_attn
    if m := _first_match(r'llama_context:\s*flash_attn\s*=\s*(\w+)', log):
        val = m.group(1).lower()
        eff['flash_attn'] = 'enabled' if val in {'1', 'true', 'on', 'enabled'} else (
            'disabled' if val in {'0', 'false', 'off', 'disabled'} else val
        )
    elif m := _first_match(r'\bflash_attn\s*=\s*(\w+)', log):
        val = m.group(1).lower()
        eff['flash_attn'] = 'enabled' if val in {'1', 'true', 'on', 'enabled'} else (
            'disabled' if val in {'0', 'false', 'off', 'disabled'} else val
        )

    # KV cache types
    if m := _first_match(r'type_k\s*=\s*([a-z0-9_]+)', log):
        eff['type_k'] = m.group(1).lower()
    elif m := _first_match(r'KV self size.*?\(K:\s*([a-z0-9_]+),\s*V:\s*([a-z0-9_]+)\)', log):
        eff['type_k'] = m.group(1).lower()
        eff['type_v'] = m.group(2).lower()
    if eff['type_v'] is None and (m := _first_match(r'type_v\s*=\s*([a-z0-9_]+)', log)):
        eff['type_v'] = m.group(1).lower()
    if eff['type_k'] is None and (m := _first_match(r'llama_kv_cache.*?\bK\b.*?:\s*([a-z0-9_]+)', log)):
        eff['type_k'] = m.group(1).lower()

    # Offloaded layers
    if m := _first_match(r'offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU', log):
        eff['n_gpu_layers_offloaded'] = f'{m.group(1)}/{m.group(2)}'
    elif m := _first_match(r'llm_load_tensors:\s*offloading\s+(\d+)\s+repeating\s+layers\s+to\s+GPU', log):
        eff['n_gpu_layers_offloaded'] = int(m.group(1))

    # Threads
    if m := _first_match(r'n_threads\s*=\s*(\d+)', log):
        eff['threads'] = int(m.group(1))
    elif 'n_threads' in params:
        eff['threads'] = _parse_int(params['n_threads'])

    # kv_unified / swa_full / cache_reuse / ctx_shift
    if m := _first_match(r'\bkv_unified\s*=\s*(\w+)', log):
        eff['kv_unified'] = _parse_bool(m.group(1))
    if m := _first_match(r'\bswa_full\s*=\s*(\w+)', log):
        eff['swa_full'] = _parse_bool(m.group(1))
    if m := _first_match(r'\bcache_reuse\s*=\s*(\d+)', log):
        eff['cache_reuse'] = int(m.group(1))
    if m := _first_match(r'\bctx_shift\s*=\s*(\w+)', log):
        eff['ctx_shift'] = _parse_bool(m.group(1))
    elif m := _first_match(r'context shift is (enabled|disabled)', log):
        eff['ctx_shift'] = m.group(1).lower() == 'enabled'

    # Speculative decoding
    if m := _first_match(r'\bspec_type\s*=\s*([a-z0-9_-]+)', log):
        eff['spec_type'] = m.group(1).lower()
    if m := _first_match(r'speculative.*?draft model:\s*(\S+)', log):
        eff['spec_draft'] = m.group(1)

    # Fallback from explicit requested_args ONLY for flags not emitted by older logs,
    # keeping log/props authoritative whenever present.
    if requested_args:
        arg_map: dict[str, str | bool] = {}
        i = 0
        while i < len(requested_args):
            tok = str(requested_args[i])
            if tok.startswith('--'):
                if i + 1 < len(requested_args) and not str(requested_args[i + 1]).startswith('--'):
                    arg_map[tok] = str(requested_args[i + 1])
                    i += 2
                    continue
                arg_map[tok] = True
            i += 1
        if eff['cache_reuse'] is None and '--cache-reuse' in arg_map:
            eff['cache_reuse'] = _parse_int(arg_map['--cache-reuse'])
        if eff['ctx_shift'] is None and '--no-context-shift' in arg_map:
            eff['ctx_shift'] = False
        if eff['spec_type'] is None and '--spec-type' in arg_map:
            eff['spec_type'] = str(arg_map['--spec-type']).lower()
        if eff['spec_draft'] is None and '--spec-draft-model' in arg_map:
            eff['spec_draft'] = str(arg_map['--spec-draft-model'])

    return eff


def parse_system_info(startup_log: str = '') -> dict[str, Any]:
    """Extract version and system_info lines from llama-server startup log."""
    info: dict[str, Any] = {'version': None, 'system_info': None}
    if m := re.search(r'version:\s*([^\n]+)', startup_log):
        info['version'] = m.group(1).strip()
    if m := re.search(r'system_info:\s*([^\n]+)', startup_log):
        info['system_info'] = m.group(1).strip()
    return info


def compare_effective_configs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    ignore_keys: set[str] | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Return (matched, diffs) comparing two effective server configs.

    Any key where both sides are known and differ, or where one side is known
    and the other is None (indicating default drift / silent flag change),
    is flagged as a mismatch.
    """
    skip = ignore_keys or set()
    diffs: list[dict[str, Any]] = []
    for key in EFFECTIVE_KEYS:
        if key in skip:
            continue
        b_val = baseline.get(key)
        c_val = candidate.get(key)
        if b_val != c_val:
            diffs.append({'key': key, 'baseline': b_val, 'candidate': c_val})
    return (len(diffs) == 0), diffs


def explicit_perf_flags(profile: dict[str, Any]) -> list[str]:
    """Return explicit default performance flags so llama.cpp default drift is eliminated."""
    defaults = {
        '--flash-attn': str(profile.get('flash_attn', 'on')),
        '--cache-type-k': str(profile.get('cache_type_k', 'f16')),
        '--cache-type-v': str(profile.get('cache_type_v', 'f16')),
        '--batch-size': str(profile.get('batch_size', 512)),
        '--ubatch-size': str(profile.get('ubatch_size', 256)),
        '--cache-reuse': str(profile.get('cache_reuse', 0)),
    }
    if threads := profile.get('threads'):
        defaults['--threads'] = str(threads)
    existing = [str(t) for t in (*profile.get('default_engine_flags', []), *profile.get('engine_flags', []))]
    flags: list[str] = []
    for flag, val in defaults.items():
        if flag not in existing:
            flags.extend([flag, val])
    if '--no-context-shift' not in existing and '--context-shift' not in existing:
        flags.append('--no-context-shift')
    return flags
