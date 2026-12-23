"""Common launch, timing and evidence format for matched text screens."""
from collections import defaultdict
import hashlib
import json
import math
import os
import statistics

from autobench_stats import abba_design
from harness.contention import ArmMonitor, evaluate_run_contention
from harness.effective_config import compare_effective_configs


def profile_identity(profile, source=None):
    """Return stable profile_id if declared, else a deterministic fallback from source/fixture/ctx/command."""
    if pid := (profile or {}).get('profile_id'):
        return str(pid)
    src = source or (profile or {}).get('watch') or (profile or {}).get('source') or 'unknown'
    cmd = (profile or {}).get('command') or []
    adapter = next((str(x).split('/')[-1] for x in cmd if str(x).endswith('.py')), 'unknown')
    fixture = os.path.basename(str((profile or {}).get('fixture') or (profile or {}).get('model_file') or ''))
    ctx = (profile or {}).get('context_size')
    return f'{src}|{adapter}|{fixture}|{ctx}'


def comparison_contract_hash(profile, result=None, environment=None):
    """Compute a stable digest of observed measurement conditions for calibration, history, and deduplication."""
    profile = profile or {}
    result = result or {}
    environment = environment or {}
    cfg = (result.get('config') or {}).get('effective') or {}
    gpu = environment.get('gpu') or {}
    kv_k = cfg.get('type_k') or profile.get('kv_encoding') or profile.get('kv_cache_type')
    kv_v = cfg.get('type_v') or kv_k
    payload = {
        'suite_revision': profile.get('suite_revision'),
        'track_id': profile.get('track_id'),
        'cohort_kind': result.get('cohort_kind') or profile.get('cohort_kind'),
        'comparison_design': result.get('comparison_design') or profile.get('comparison_design'),
        'os_driver_abi': result.get('os_driver_abi') or profile.get('os_driver_abi') or environment.get('platform_kind'),
        'gpu_name': gpu.get('name'),
        'gpu_driver_version': gpu.get('driver_version'),
        'cpu': environment.get('cpu'),
        'os_build': environment.get('os_build'),
        'kernel': environment.get('kernel'),
        'artifact_sha256': (profile.get('baseline') or {}).get('model_sha256') or profile.get('model_sha256'),
        'allocated_ctx': cfg.get('n_ctx') or profile.get('context_size'),
        'n_ctx_per_slot': cfg.get('n_ctx_per_slot'),
        'n_parallel': cfg.get('n_parallel'),
        'ctx_shift': cfg.get('ctx_shift'),
        'decode_budget': profile.get('context_decode_tokens'),
        'type_k': kv_k,
        'type_v': kv_v,
        'flash_attn': cfg.get('flash_attn') or profile.get('flash_attn'),
        'spec_mode': cfg.get('spec_type') or profile.get('spec_mode'),
        'residency_class': result.get('residency_class'),
        'prompt_bank_sha256': result.get('prompt_bank_sha256') or profile.get('prompt_bank_sha256'),
        'repeat_policy': profile.get('prefill_repeats') or profile.get('suite_revision'),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def schedule(profile):
    if os.environ.get('AUTOBENCH_LEASE') == 'labflow':
        from harness.lease import detect_daily_driver
        router = profile.get('router_container') or os.environ.get('AUTOBENCH_ROUTER_CONTAINER')
        driver = detect_daily_driver(router_container=router, labflow_admitted=True)
        if driver['detected']:
            raise RuntimeError(f"Server still active after Labflow admission: {driver['identity']}")
    return abba_design(blocks=int(profile.get('blocks', 2)), seed=profile.get('randomization_seed', 42))


def timing_samples(item, length, rep, probe, *, expected_prompt_ids_sha256=None):
    timing = probe['timings']
    if timing.get('prompt_n') != length or timing.get('cache_n') != 0:
        raise ValueError(f'Expected {length} measured cold input tokens, got {timing}')
    if expected_prompt_ids_sha256 is not None:
        observed_sha = probe.get('submitted_token_ids_sha256')
        if observed_sha != expected_prompt_ids_sha256:
            raise ValueError(
                f'Submitted token IDs SHA-256 {observed_sha!r} != expected {expected_prompt_ids_sha256!r}'
            )
    base = dict(item, length=length, rep=rep, prompt_n=length, cache_n=0,
                predicted_n=timing.get('predicted_n'))
    for extra in ('finish_reason', 'decode_tokens_counted', 'decode_ms', 'decode_formula'):
        if extra in timing:
            base[extra] = timing[extra]
        elif extra in probe:
            base[extra] = probe[extra]
    for metric, unit, value, source in (
        ('prefill', 'tok/s', timing.get('prompt_per_second'), 'server'),
        ('decode', 'tok/s', timing.get('predicted_per_second') if (base['predicted_n'] or 0) > 1 else None, 'server'),
        ('ttft', 's', probe.get('ttft_s'), 'client'),
        ('itl_p95', 's', probe.get('itl_p95_s'), 'client'),
        ('chunk_gap_p95', 's', probe.get('chunk_gap_p95_s'), 'client_chunk_gap'),
    ):
        if value and value > 0:
            yield dict(base, metric=metric, unit=unit, value=float(value),
                       source=probe.get('sources', {}).get(metric, source))


def sample_label(metric, length):
    label = f'{length // 1024}K' if length and length % 1024 == 0 else str(length or 'panel')
    return f'{label} {metric}'


def summarize(design, samples, reports, configs):
    values = defaultdict(lambda: defaultdict(list))
    for s in samples:
        values[(s['metric'], s['length'], s['arm'])][s['launch']].append(s['value'])
    metrics = {}
    for (metric, length, arm), by_launch in values.items():
        role = 'baseline' if arm == 'baseline' else 'matched'
        metrics.setdefault(sample_label(metric, length), {})[role] = round(statistics.median(
            statistics.median(v) for v in by_launch.values()), 6)
    result = dict(design=design, samples=samples, metrics=metrics, contention=evaluate_run_contention(reports))
    if configs:
        baseline = next(cfg for arm, cfg in configs if arm == 'baseline')
        candidate = next(cfg for arm, cfg in configs if arm == 'candidate')
        diffs = []
        for i, (_, cfg) in enumerate(configs, 1):
            _, changes = compare_effective_configs(baseline, cfg)
            diffs.extend(dict(change, launch=i) for change in changes)
        result['config'] = dict(effective=candidate, baseline_effective=baseline,
                                effective_match=not diffs, diffs=diffs)
    return result


def measure_screen(profile, measure, *, preflight_fn=None):
    from harness.contention import preflight_telemetry_check
    if profile.get('telemetry_preflight'):
        pf = (preflight_fn or preflight_telemetry_check)()
        if not pf.get('ok'):
            raise RuntimeError('Telemetry preflight failed before launch 1: ' + '; '.join(pf.get('reasons') or ['unknown']))
    design = schedule(profile)
    samples, reports, configs, labels = [], [], [], []
    headroom = {'baseline': True, 'candidate': True}
    for item in design['schedule']:
        arm = item['arm']
        label = f"launch-{item['launch']:02d}-{arm}"
        labels.append(label)
        with ArmMonitor() as monitor:
            row = measure(arm, label)
        reports.append(monitor.report(item, row.get('sentinel_drift_pct', 0)))
        if 'effective_config' in row:
            configs.append((arm, row['effective_config']))
        headroom[arm] &= bool(row.get('memory', {}).get('full_benchmark_headroom_passed', True))
        approximate_api = profile.get('cohort_kind') == 'approximate_text_api'
        expected_hashes = profile.get('prompt_ids_sha256_by_length') or {}
        for target, group in row['prefills'].items():
            declared_target = int(target)
            exp_hash = expected_hashes.get(str(target))
            for rep, probe in enumerate(group['samples'], 1):
                expected_len = probe['timings']['prompt_n'] if approximate_api else declared_target
                samples.extend(
                    dict(s, target_length=declared_target)
                    for s in timing_samples(
                        item, expected_len, rep, probe, expected_prompt_ids_sha256=exp_hash
                    )
                )
        for metric, field, unit in [('decode', 'c1_decode', 'tok/s'), ('ttft', 'ttft_short_s', 's'),
                                    ('startup', 'startup_s', 's'), ('vram_peak_mib', 'gpu_peak_used_mib', 'MiB')]:
            value = row.get(field) if metric != 'vram_peak_mib' else row.get('memory', {}).get(field)
            if value:
                samples.append(dict(item, rep=1, metric=metric, length=None, unit=unit, value=value, source='panel'))
    result = summarize(design, samples, reports, configs)
    result.update(attempts=labels, headroom=headroom)
    return result


def evaluate_run(state, job, environment, result):
    """One verdict authority for workers and standalone runs, including A/A writes."""
    from adapters.benchmark_workloads import quality_suite_status
    from autobench_stats import NoiseRegistry, evaluate_samples
    from harness.compat import acquire_file_lock

    if not result.get('samples') or 'arm' not in result['samples'][0]:
        if result.get('design'):
            raise ValueError('No measured samples')
        return  # Single-endpoint and smoke tests keep their own result format.
    profile = job['profile']
    baseline = profile['baseline']
    same = job['release']['revision'] == baseline['revision']
    gpu = environment.get('gpu') or {}
    fp = {k: environment.get(k) for k in ('platform_kind', 'os_build', 'kernel')}
    fp.update(driver_version=gpu.get('driver_version'), gpu_name=gpu.get('name'))
    registry = NoiseRegistry(state / 'noise-registry.json')
    host = NoiseRegistry.fingerprint_hash(fp)
    model = baseline.get('model_sha256') or baseline.get('sha256') or 'any'
    engine = job['source']
    contract_hash = comparison_contract_hash(profile, result, environment)
    if result.get('design'):
        # Do not borrow calibration across profiles, adapters, KV encodings, suites, or baseline builds.
        command = profile.get('command', [])
        adapter = next((str(x).split('/')[-1] for x in command if str(x).endswith('.py')), 'unknown')
        ns = NoiseRegistry.contract_namespace(
            profile_id=profile.get('profile_id'),
            contract_hash=contract_hash,
            aa_build_sha=baseline.get('revision'),
        )
        engine = f"{engine}|{adapter}|{profile.get('backend')}|{profile.get('context_size')}|{ns}"
    else:
        adapter = 'unknown'
    quality = result.get('quality') or {}
    q_statuses = {
        role: quality_suite_status(quality.get(role))
        for role in ('baseline', 'candidate')
        if role in quality and isinstance(quality.get(role), dict)
    }
    strict_quality = bool(profile.get('strict_parity') or profile.get('require_quality'))
    expected_q_arms = {'baseline'} if same else {'baseline', 'candidate'}
    missing_q_arms = sorted(expected_q_arms - set(q_statuses))
    if any(st == 'failed' for st in q_statuses.values()):
        overall_q_status = 'failed'
    elif not missing_q_arms and all(q_statuses[r] == 'passed' for r in expected_q_arms):
        tier2_ok = bool((quality.get('kld') or {}).get('passed'))
        overall_q_status = 'quality_qualified' if tier2_ok else 'task_floor_only'
    else:
        overall_q_status = 'unverified'
    result['quality_status'] = overall_q_status
    result['comparison_contract_hash'] = contract_hash

    headroom = result.get('headroom') or {}
    match = (result.get('config') or {}).get('effective_match', True)
    invalid = bool((result.get('contention') or {}).get('invalid'))
    errors = []
    if result.get('design'):
        if result.get('same_build', same) != same:
            errors.append('Resolved builds disagree with revision identity')
        expected = {i['launch'] for i in result['design']['schedule']}
        observed = defaultdict(set)
        sources = defaultdict(set)
        counts = defaultdict(lambda: defaultdict(int))
        arms = {i['launch']: i['arm'] for i in result['design']['schedule']}
        for s in result['samples']:
            key = (s['metric'], s.get('length'))
            if not math.isfinite(s['value']) or s['value'] <= 0:
                raise ValueError(f'Invalid measurement for {key}')
            if arms.get(s['launch']) != s['arm']:
                errors.append('Arm differs from launch schedule')
            observed[key].add(s['launch'])
            counts[key][s['launch']] += 1
            sources[key].add(s.get('source'))
        if any(len(set(group.values())) > 1 for group in counts.values()):
            errors.append('Unequal repeat counts across launches')
        if any(len(group) > 1 for group in sources.values()):
            errors.append('Timing sources differ across matched launches')
        if adapter == 'native-llama.py':
            for length in profile.get('prefill_lengths', []):
                if any((metric, length) not in observed for metric in ('decode', 'prefill', 'ttft')):
                    errors.append(f'Missing native measurements at {length} tokens')
        if not expected or any(launches != expected for launches in observed.values()):
            errors.append('Incomplete or mismatched measured lengths across launches')
    if not headroom.get('baseline', True):
        errors.append('Baseline failed headroom check')
    if q_statuses.get('baseline') == 'failed':
        errors.append('Baseline failed quality check')
    if strict_quality:
        if missing_q_arms:
            errors.append(f"Missing required quality arm(s): {', '.join(missing_q_arms)}")
        elif any(q_statuses[r] != 'passed' for r in expected_q_arms):
            errors.append(f'Unverified or failed quality arms under strict_parity: {q_statuses}')
    if result.get('verdict') in ('blocked', 'invalid'):
        errors.append(result.get('reason') or result['verdict'])
    cand_q_regressed = q_statuses.get('candidate') == 'failed' or bool(result.get('quality_regressed'))
    ev = evaluate_samples(result['samples'], noise_registry=registry, host_fp=host, engine=engine,
                          model_sha=model, current_fingerprint=fp, same_build=same, effective_match=match,
                          contention_invalid=invalid, quality_regressed=cand_q_regressed,
                          headroom_regressed=not headroom.get('candidate', True))
    verdict = ev['verdict']
    if result.get('verdict') == 'blocked':
        verdict.update(overall='blocked', reasons=errors, escalate=False)
    elif errors and match and not invalid:
        verdict.update(overall='invalid', reasons=errors, escalate=False)
    result.update(summary=ev['summary'], verdict_block=verdict, verdict=verdict['overall'],
                  reason='; '.join(verdict['reasons']) or verdict['overall'])
    if same and verdict['overall'] == 'inconclusive' and not result.get('reused_probe_sets'):
        by_metric = defaultdict(lambda: defaultdict(list))
        for s in result['samples']:
            by_metric[(s['metric'], s.get('length'))][s['launch']].append(s['value'])
        with (state / 'noise-registry.lock').open('a+') as lock:
            acquire_file_lock(lock, blocking=True)
            registry = NoiseRegistry(state / 'noise-registry.json')
            for (metric, length), launches in by_metric.items():
                registry.record_aa_launch_medians(host, engine, model, metric, length,
                    [statistics.median(v) for v in launches.values()], fingerprint_details=fp)
            registry.save()
