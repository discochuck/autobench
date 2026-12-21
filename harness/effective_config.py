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

MANDATORY_EFFECTIVE_KEYS = (
    'n_ctx',
    'n_ctx_per_slot',
    'n_parallel',
    'flash_attn',
    'type_k',
    'type_v',
    'ctx_shift',
    'cache_reuse',
    'spec_type',
)

CONDITIONAL_EFFECTIVE_KEYS: dict[str, tuple[str, set[str]]] = {
    'spec_draft': ('spec_type', {'none', 'off', 'disabled'}),
}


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


def parse_placement_and_residency(
    startup_log: str = '',
    *,
    engine: str = 'llama.cpp',
    is_moe: bool = False,
    telemetry_valid: bool | None = None,
    host_fetches: int | None = None,
) -> dict[str, Any]:
    """Extract granular weight/KV placement evidence and classify residency honestly.

    Never treats `offloaded N/N layers to GPU` as proof of `all_vram` when a CPU_Mapped
    input-embedding buffer is present (llama.cpp default: llama-model.cpp:1963-1965).
    """
    log = startup_log or ''
    placement: dict[str, dict[str, Any]] = {
        'input_embeddings_device': {'value': 'unknown', 'provenance': 'unknown'},
        'output_head_device': {'value': 'unknown', 'provenance': 'unknown'},
        'repeating_layers_device': {'value': 'unknown', 'provenance': 'unknown'},
        'experts_device': {'value': 'na' if not is_moe else 'unknown', 'provenance': 'observed' if not is_moe else 'unknown'},
        'kv_cache_device': {'value': 'unknown', 'provenance': 'unknown'},
    }
    cpu_mapped_mib: float | None = None
    weight_transform = 'native_quant'

    if engine in ('llama.cpp', 'ollama', 'prism', 'sensenova', 'ik_llama'):
        if m := _first_match(r'CPU_Mapped\s+model\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB', log):
            cpu_mapped_mib = float(m.group(1))
            placement['input_embeddings_device'] = {'value': 'cpu_mmap', 'provenance': 'observed'}
        elif _first_match(r'ROCm0\s+model\s+buffer\s+size\s*=', log) and not _first_match(r'CPU(?:_Mapped)?\s+model\s+buffer\s+size', log):
            placement['input_embeddings_device'] = {'value': 'gpu', 'provenance': 'observed'}

        if _first_match(r'offloading\s+output\s+layer\s+to\s+GPU', log):
            placement['output_head_device'] = {'value': 'gpu', 'provenance': 'observed'}
        elif _first_match(r'output\s+layer\s+assigned\s+to\s+CPU', log):
            placement['output_head_device'] = {'value': 'cpu', 'provenance': 'observed'}

        if m := _first_match(r'offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU', log):
            off, tot = int(m.group(1)), int(m.group(2))
            placement['repeating_layers_device'] = {
                'value': 'gpu_all' if off >= tot and tot > 0 else 'partial_cpu',
                'provenance': 'observed',
                'detail': f'{off}/{tot}',
            }
            if off >= tot and tot > 0 and placement['output_head_device']['value'] == 'unknown':
                placement['output_head_device'] = {'value': 'gpu', 'provenance': 'observed'}
            if is_moe:
                placement['experts_device'] = {
                    'value': 'gpu_all' if off >= tot and tot > 0 else 'host_tiered_offload',
                    'provenance': 'observed',
                }

        if _first_match(r'llama_kv_cache:\s*(?:ROCm\d+|CUDA\d+|Vulkan\d+|Metal)\s+KV\s+buffer\s+size\s*=', log):
            placement['kv_cache_device'] = {'value': 'gpu_all', 'provenance': 'observed'}
        elif _first_match(r'llama_kv_cache:\s*CPU[^\n]*KV\s+buffer\s+size\s*=', log):
            placement['kv_cache_device'] = {'value': 'host_streamed', 'provenance': 'observed'}

    elif engine == 'maya':
        if _first_match(r'\bpath=offload\b', log) or _first_match(r'experts in pinned', log):
            placement['experts_device'] = {'value': 'host_tiered_offload', 'provenance': 'observed'}
        elif _first_match(r'\bpath=resident\b', log) or (
            _first_match(r'every expert stays in VRAM', log)
            and (_first_match(r'\bpath=cache\b', log) or _first_match(r'expert cache,\s*GPU\s*\d+:', log))
        ):
            placement['experts_device'] = {'value': 'gpu_all', 'provenance': 'observed'}
            placement['repeating_layers_device'] = {'value': 'gpu_all', 'provenance': 'observed'}
        if _first_match(r'dense weights in VRAM', log):
            placement['output_head_device'] = {'value': 'gpu', 'provenance': 'observed'}
            placement['input_embeddings_device'] = {'value': 'gpu', 'provenance': 'observed'}
        if _first_match(r'\bkv_ram=[1-9]\d*\b', log) or _first_match(r'kv streaming:\s*on', log):
            placement['kv_cache_device'] = {'value': 'host_streamed', 'provenance': 'observed'}
        elif _first_match(r'kv cache:\s*(?:FP8|FP16)', log) or _first_match(r'\bkv_ram=0\b', log):
            placement['kv_cache_device'] = {'value': 'gpu_all', 'provenance': 'observed'}

    elif engine == 'strata':
        if _first_match(r'embed_host_tail\s*=\s*(?:1|true)|embedding\s+in\s+pinned\s+host\s+RAM', log):
            placement['input_embeddings_device'] = {'value': 'host_pinned', 'provenance': 'observed'}
        elif _first_match(r'\[ink-hip\]', log):
            placement['input_embeddings_device'] = {'value': 'gpu', 'provenance': 'observed'}
        if _first_match(r'F_BF16|dense.*bf16', log):
            weight_transform = 'dense_expanded_bf16'
        elif _first_match(r'gate_up\s+S_K\s+[1-9]\d*', log) and _first_match(r'GGUF_RAW', log):
            weight_transform = 'mixed_gguf_raw_and_sk_transcode'
        elif _first_match(r'gate_up\s+S_K\s+[1-9]\d*', log):
            weight_transform = 'sk_transcoded'
        if (
            (_first_match(r'ram_experts_gb|ssd_experts', log) and not _first_match(r'ram_experts=0', log))
            or _first_match(r'keeping\s+them\s+in\s+RAM|did\s+not\s+fit\s+--vram-experts-gb', log)
        ):
            placement['experts_device'] = {'value': 'host_tiered_offload', 'provenance': 'observed'}
        elif _first_match(r'\[ink-hip\]\s*expert codec classes', log):
            placement['experts_device'] = {'value': 'gpu_all', 'provenance': 'observed'}
            placement['repeating_layers_device'] = {'value': 'gpu_all', 'provenance': 'observed'}
            placement['output_head_device'] = {'value': 'gpu', 'provenance': 'observed'}
        if _first_match(r'\[kv\]\s*hip:', log) and not _first_match(r'kv_offload=on', log):
            placement['kv_cache_device'] = {'value': 'gpu_all', 'provenance': 'observed'}

    host_offload_hit = (
        placement['repeating_layers_device']['value'] == 'partial_cpu'
        or placement['output_head_device']['value'] == 'cpu'
        or placement['experts_device']['value'] == 'host_tiered_offload'
        or placement['kv_cache_device']['value'] == 'host_streamed'
        or (host_fetches is not None and host_fetches > 0)
    )
    required_keys = ('input_embeddings_device', 'output_head_device', 'repeating_layers_device', 'kv_cache_device')
    if is_moe:
        required_keys = (*required_keys, 'experts_device')
    all_observed = all(placement[k]['provenance'] == 'observed' for k in required_keys)

    if host_offload_hit:
        residency_class = 'host_offloaded'
    elif not all_observed or telemetry_valid is False:
        residency_class = 'residency_unverified'
    elif placement['input_embeddings_device']['value'] == 'gpu':
        residency_class = 'all_vram'
    elif placement['input_embeddings_device']['value'] in ('cpu_mmap', 'host_pinned'):
        residency_class = 'gpu_compute_cpu_input_embed'
    else:
        residency_class = 'residency_unverified'

    return {
        'placement': placement,
        'residency_class': residency_class,
        'weight_transform': weight_transform,
        'cpu_mapped_mib': cpu_mapped_mib,
    }


def parse_effective_config_with_provenance(
    props: dict[str, Any] | None = None,
    startup_log: str = '',
    requested_args: list[str] | None = None,
    *,
    engine: str = 'llama.cpp',
    is_moe: bool = False,
    telemetry_valid: bool | None = None,
) -> dict[str, Any]:
    """Parse effective server config alongside per-field provenance and granular placement."""
    props = props or {}
    log = startup_log or ''
    gen = props.get('default_generation_settings') or {}
    params = gen.get('params') or {}

    eff: dict[str, Any] = {k: None for k in EFFECTIVE_KEYS}
    prov: dict[str, str] = {k: 'unknown' for k in EFFECTIVE_KEYS}

    def set_obs(key: str, val: Any) -> None:
        if val is not None:
            eff[key] = val
            prov[key] = 'observed'

    def set_req(key: str, val: Any) -> None:
        if eff[key] is None and val is not None:
            eff[key] = val
            prov[key] = 'requested'

    # n_ctx / n_ctx_per_slot / n_parallel
    set_obs('n_ctx_per_slot', _parse_int(gen.get('n_ctx')))
    set_obs('n_parallel', _parse_int(props.get('total_slots')))
    if eff['n_parallel'] is None and (m := _first_match(r'llama_context:\s*n_seq_max\s*=\s*(\d+)', log)):
        set_obs('n_parallel', int(m.group(1)))
    if m := _first_match(r'llama_context:\s*n_ctx\s*=\s*(\d+)', log):
        set_obs('n_ctx', int(m.group(1)))
    if eff['n_ctx_per_slot'] is None:
        if m := _first_match(r'llama_context:\s*n_ctx_seq\s*=\s*(\d+)', log):
            set_obs('n_ctx_per_slot', int(m.group(1)))
        elif m := _first_match(r'n_ctx_per_seq\s*\((\d+)\)', log):
            set_obs('n_ctx_per_slot', int(m.group(1)))
    if eff['n_ctx'] is None and eff['n_ctx_per_slot'] is not None:
        eff['n_ctx'] = eff['n_ctx_per_slot'] * (eff['n_parallel'] or 1)
        prov['n_ctx'] = 'observed' if eff['n_parallel'] is not None else 'requested'
    if eff['n_ctx_per_slot'] is None and eff['n_ctx'] is not None:
        eff['n_ctx_per_slot'] = eff['n_ctx'] // max(1, eff['n_parallel'] or 1)
        prov['n_ctx_per_slot'] = 'observed' if eff['n_parallel'] is not None else 'requested'

    # batch / ubatch
    if m := _first_match(r'llama_context:\s*n_batch\s*=\s*(\d+)', log):
        set_obs('n_batch', int(m.group(1)))
    elif m := _first_match(r'\bn_batch\s*=\s*(\d+)', log):
        set_obs('n_batch', int(m.group(1)))
    if m := _first_match(r'llama_context:\s*n_ubatch\s*=\s*(\d+)', log):
        set_obs('n_ubatch', int(m.group(1)))
    elif m := _first_match(r'\bn_ubatch\s*=\s*(\d+)', log):
        set_obs('n_ubatch', int(m.group(1)))

    # flash_attn
    if m := _first_match(r'llama_context:\s*flash_attn\s*=\s*(\w+)', log):
        val = m.group(1).lower()
        set_obs('flash_attn', 'enabled' if val in {'1', 'true', 'on', 'enabled'} else (
            'disabled' if val in {'0', 'false', 'off', 'disabled'} else val
        ))
    elif m := _first_match(r'\bflash_attn\s*=\s*(\w+)', log):
        val = m.group(1).lower()
        set_obs('flash_attn', 'enabled' if val in {'1', 'true', 'on', 'enabled'} else (
            'disabled' if val in {'0', 'false', 'off', 'disabled'} else val
        ))

    # KV cache types (check explicit type_k=, (K: X, V: Y), and Ollama/llama.cpp K (q4_0): 576 MiB, V (q4_0): 576 MiB)
    if m := _first_match(r'type_k\s*=\s*([a-z0-9_]+)', log):
        set_obs('type_k', m.group(1).lower())
    elif m := _first_match(r'KV self size.*?\(K:\s*([a-z0-9_]+),\s*V:\s*([a-z0-9_]+)\)', log):
        set_obs('type_k', m.group(1).lower())
        set_obs('type_v', m.group(2).lower())
    elif m := _first_match(r'llama_kv_cache:.*?K\s*\(([a-z0-9_]+)\)\s*:.*?V\s*\(([a-z0-9_]+)\)\s*:', log):
        set_obs('type_k', m.group(1).lower())
        set_obs('type_v', m.group(2).lower())
    elif m := _first_match(r'KV self size.*?K\s*\(([a-z0-9_]+)\)\s*:.*?V\s*\(([a-z0-9_]+)\)\s*:', log):
        set_obs('type_k', m.group(1).lower())
        set_obs('type_v', m.group(2).lower())
    if eff['type_v'] is None and (m := _first_match(r'type_v\s*=\s*([a-z0-9_]+)', log)):
        set_obs('type_v', m.group(1).lower())
    if eff['type_k'] is None and (m := _first_match(r'llama_kv_cache.*?\bK\b\s*\(([a-z0-9_]+)\)', log)):
        set_obs('type_k', m.group(1).lower())
    if eff['type_v'] is None and (m := _first_match(r'llama_kv_cache.*?\bV\b\s*\(([a-z0-9_]+)\)', log)):
        set_obs('type_v', m.group(1).lower())

    # Offloaded layers
    if m := _first_match(r'offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU', log):
        set_obs('n_gpu_layers_offloaded', f'{m.group(1)}/{m.group(2)}')
    elif m := _first_match(r'llm_load_tensors:\s*offloading\s+(\d+)\s+repeating\s+layers\s+to\s+GPU', log):
        set_obs('n_gpu_layers_offloaded', int(m.group(1)))

    # Threads
    if m := _first_match(r'n_threads\s*=\s*(\d+)', log):
        set_obs('threads', int(m.group(1)))
    elif 'n_threads' in params:
        set_obs('threads', _parse_int(params['n_threads']))

    # kv_unified / swa_full / cache_reuse / ctx_shift
    if m := _first_match(r'\bkv_unified\s*=\s*(\w+)', log):
        set_obs('kv_unified', _parse_bool(m.group(1)))
    if m := _first_match(r'\bswa_full\s*=\s*(\w+)', log):
        set_obs('swa_full', _parse_bool(m.group(1)))
    if m := _first_match(r'\bcache_reuse\s*=\s*(\d+)', log):
        set_obs('cache_reuse', int(m.group(1)))
    if m := _first_match(r'\bctx_shift\s*=\s*(\w+)', log):
        set_obs('ctx_shift', _parse_bool(m.group(1)))
    elif m := _first_match(r'context shift is (enabled|disabled)', log):
        set_obs('ctx_shift', m.group(1).lower() == 'enabled')

    # Speculative decoding
    if m := _first_match(r'\bspec_type\s*=\s*([a-z0-9_-]+)', log):
        set_obs('spec_type', m.group(1).lower())
    if m := _first_match(r'speculative.*?draft model:\s*(\S+)', log):
        set_obs('spec_draft', m.group(1))

    # Fallback from explicit requested_args ONLY with provenance='requested',
    # keeping log/props authoritative whenever observed.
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
        if '--cache-reuse' in arg_map:
            set_req('cache_reuse', _parse_int(arg_map['--cache-reuse']))
        if '--no-context-shift' in arg_map:
            set_req('ctx_shift', False)
        if '--spec-type' in arg_map:
            set_req('spec_type', str(arg_map['--spec-type']).lower())
        if '--spec-draft-model' in arg_map:
            set_req('spec_draft', str(arg_map['--spec-draft-model']))

    # Mark conditional keys inapplicable when governing feature is confirmed off.
    for cond_key, (gov_key, off_vals) in CONDITIONAL_EFFECTIVE_KEYS.items():
        gov_val = str(eff.get(gov_key) or '').lower()
        if gov_val in off_vals and eff.get(cond_key) is None:
            prov[cond_key] = 'inapplicable'

    residency = parse_placement_and_residency(
        log, engine=engine, is_moe=is_moe, telemetry_valid=telemetry_valid
    )
    return {
        'values': eff,
        'provenance': prov,
        **residency,
    }


def parse_effective_config(
    props: dict[str, Any] | None = None,
    startup_log: str = '',
    requested_args: list[str] | None = None,
) -> dict[str, Any]:
    """Extract effective server configuration from /props JSON and startup log text."""
    return parse_effective_config_with_provenance(
        props, startup_log, requested_args=requested_args
    )['values']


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
    strict: bool = False,
    baseline_provenance: dict[str, str] | None = None,
    candidate_provenance: dict[str, str] | None = None,
    mandatory_keys: tuple[str, ...] = MANDATORY_EFFECTIVE_KEYS,
) -> tuple[bool, list[dict[str, Any]]]:
    """Return (matched, diffs) comparing two effective server configs.

    In default mode, catches value differences and one-sided None drift.
    In `strict=True` mode, also rejects missing (`None == None`) or non-`observed` values on
    mandatory keys while skipping conditional keys (e.g., `spec_draft`) that are inapplicable
    when their governing mode is confirmed off on both sides.
    """
    skip = set(ignore_keys or ())
    mandatory = set(mandatory_keys)
    diffs: list[dict[str, Any]] = []
    for key in EFFECTIVE_KEYS:
        if key in skip:
            continue
        b_val = baseline.get(key)
        c_val = candidate.get(key)
        if strict and key in CONDITIONAL_EFFECTIVE_KEYS:
            gov_key, off_vals = CONDITIONAL_EFFECTIVE_KEYS[key]
            b_off = str(baseline.get(gov_key) or '').lower() in off_vals
            c_off = str(candidate.get(gov_key) or '').lower() in off_vals
            if b_off and c_off and b_val is None and c_val is None:
                continue
        if b_val != c_val:
            diffs.append({'key': key, 'baseline': b_val, 'candidate': c_val})
            continue
        if strict and key in mandatory:
            if b_val is None or c_val is None:
                diffs.append({'key': key, 'baseline': b_val, 'candidate': c_val, 'reason': 'missing_mandatory'})
                continue
            if baseline_provenance is not None and baseline_provenance.get(key) != 'observed':
                diffs.append({
                    'key': key, 'baseline': b_val, 'candidate': c_val,
                    'reason': f"baseline_provenance={baseline_provenance.get(key, 'unknown')}",
                })
                continue
            if candidate_provenance is not None and candidate_provenance.get(key) != 'observed':
                diffs.append({
                    'key': key, 'baseline': b_val, 'candidate': c_val,
                    'reason': f"candidate_provenance={candidate_provenance.get(key, 'unknown')}",
                })
    return (len(diffs) == 0), diffs


def explicit_perf_flags(profile: dict[str, Any], *, is_ik: bool = False) -> list[str]:
    """Return explicit default performance flags so llama.cpp default drift is eliminated."""
    defaults = {
        '--flash-attn': str(profile.get('flash_attn', 'on')),
        '--cache-type-k': str(profile.get('cache_type_k', 'f16')),
        '--cache-type-v': str(profile.get('cache_type_v', 'f16')),
        '--batch-size': str(profile.get('batch_size', 512)),
        '--ubatch-size': str(profile.get('ubatch_size', 256)),
    }
    if not is_ik:
        defaults['--cache-reuse'] = str(profile.get('cache_reuse', 0))
    if threads := profile.get('threads'):
        defaults['--threads'] = str(threads)
    existing = [str(t) for t in (*profile.get('default_engine_flags', []), *profile.get('engine_flags', []))]
    flags: list[str] = []
    for flag, val in defaults.items():
        if flag not in existing:
            flags.extend([flag, val])
    if '--no-context-shift' not in existing and '--context-shift' not in existing:
        if is_ik:
            flags.extend(['--context-shift', 'off'])
        else:
            flags.append('--no-context-shift')
    return flags
