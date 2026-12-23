"""Screen two revisions of one GGUF with the existing ROCm inference harness."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import sys
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from autobench import candidates, digest, stage_model, write
from autobench_stats import (
    DEFAULT_DELTAS, reps_for_length, reps_for_suite, resolve_screening_tier,
)
from benchmark_workloads import (
    Checkpoints, REPAIR_TASKS, percentile, quality_suite_passed,
)
from harness.screen import measure_screen, sample_label, timing_samples
from harness.backends import docker_device_flags
from harness.effective_config import (
    explicit_perf_flags, parse_effective_config, parse_effective_config_with_provenance, parse_system_info,
)
from harness.environment import detect_platform
from harness.prompt_bank import PromptBank, token_ids_sha256

HARNESS = HERE.parent / 'harness'


def prepare(job, output):
    profile = job['profile']
    pin = profile['baseline']
    path = Path(pin['local_path']) if 'local_path' in pin else None
    if path and path.is_file():
        with path.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != pin['sha256']:
                raise ValueError('Local baseline GGUF checksum mismatch')
    else:
        host, repo = job['source'].split('/', 1)
        release = next(candidates({'host': host, 'repo': repo, 'branch': pin['revision']}))
        if release['revision'] != pin['revision']:
            raise ValueError('Baseline revision mismatch')
        if not any(f['name'] == pin['filename'] and f['hash'] == pin['sha256'] for f in release['files']):
            raise ValueError('Baseline weight checksum mismatch')
        baseline_job = dict(job, release=release, profile=dict(
            profile, model_file=re.escape(pin['filename'])))
        path = Path(stage_model(output.parents[2], baseline_job))
    models = {'baseline': str(path), 'candidate': job.get('model_path', str(path))}
    if runtime := profile.get('baseline_runtime'):
        write(output / 'runtime-paths.json', dict.fromkeys(models, runtime))
    write(output / 'models.json', models)


def hull(row):
    return {
        'decode': row['c1_decode'],
        'prefill4k': row['prefills']['4096']['timings']['prompt_per_second'],
        'prefill8k': row['prefills']['8192']['timings']['prompt_per_second'],
        'ttft': row['ttft_short_s'],
    }


def climb(experiment, bench, config, output, quality_enabled):
    configs = output / 'configs'
    configs.mkdir(exist_ok=True)

    def measure(config, label):
        write(configs / f'{label}.json', config)
        return experiment.measure(config, label)

    def compare(trial, controls, metric):
        target = hull(trial)
        references = [hull(control) for control in controls]
        texts = [sample['text'] for sample in trial['samples']]
        equivalent = all(texts == [sample['text'] for sample in control['samples']]
                         for control in controls)
        dec_tol = 1.0 - DEFAULT_DELTAS['decode']['delta']
        ttft_tol = 1.0 + DEFAULT_DELTAS['ttft']['delta']
        accepted = equivalent and all(
            target[metric] >= reference[metric] * 1.05
            and all(target[key] >= reference[key] * dec_tol for key in ('prefill4k', 'prefill8k', 'decode'))
            and target['ttft'] <= reference['ttft'] * ttft_tol
            for reference in references
        )
        return {'accepted': accepted, 'greedy_equivalent': equivalent,
                'metrics': target, 'controls': references}

    best = config
    baseline = left = measure(best, 'control-initial')
    best_row = baseline
    decisions = []
    trials = [
        ('ub128', ['--ubatch-size', 128], 'prefill8k'),
        ('ub512', ['--ubatch-size', 512], 'prefill8k'),
        ('batch1024', ['--batch-size', 1024], 'prefill8k'),
    ]
    if experiment.draft_model:
        trials.append(('dspark', ['--spec-type', 'draft-dspark', '--spec-draft-model',
                                  '/weights/draft.gguf', '--spec-draft-n-max', 4], 'decode'))
    for label, changes, metric in trials:
        args = best['args']
        for flag, value in zip(changes[::2], changes[1::2]):
            args = bench.replace_arg(args, flag, value)
        trial = {'name': label, 'args': args}
        try:
            tested = measure(trial, label)
        except RuntimeError as error:
            if label != 'dspark':
                raise
            decision = {'trial': label, 'accepted': False, 'error': str(error)}
            decisions.append(decision)
            write(output / 'decisions.json', decisions)
            bench.journal(f'{label}: rejected, {error}')
            experiment.watch.check()
            break
        right = measure(best, f'control-{label}')
        decision = compare(tested, (left, right), metric)
        left = right
        if decision['accepted']:
            repeat = measure(trial, f'confirm-{label}')
            right = measure(best, f'control-confirm-{label}')
            decision['confirmation'] = compare(repeat, (left, right), metric)
            decision['accepted'] = decision['confirmation']['accepted']
            left = right
            if decision['accepted']:
                best, best_row = trial, repeat
                left = measure(best, f'control-best-{label}')
        decisions.append({'trial': label, **decision})
        write(output / 'decisions.json', decisions)
        bench.journal(f'{label}: ' + ('accepted' if decision['accepted'] else 'rejected'))
    gates = experiment.long_gate(best)
    passed = all(gate['passed'] and gate['memory']['full_benchmark_headroom_passed'] for gate in gates)
    quality = text_quality(experiment, bench, output, 'retained') if quality_enabled else None
    if quality is not None:
        passed &= quality['passed'] == quality['scored']
        write(output / 'quality.json', {'retained': quality})
    write(output / 'best-config.json', {**best, 'validated': passed})
    write(output / 'result.json', {
        'verdict': 'improved' if passed and best != config else 'inconclusive',
        'qualified': passed, 'best': best['name'], 'gates': gates, 'quality': quality,
        'metrics': {name: {'baseline': value, 'tuned': hull(best_row)[name]}
                    for name, value in hull(baseline).items()},
        'reason': 'Single-user exact-length prefill hill-climb with bracketing controls and retrieval gates.',
    })


def text_quality(experiment, bench, output, role, *, grader_image=None):
    """Use fixed functional tests and context retrieval on the measured runtime."""
    image = grader_image or os.environ.get('AUTOBENCH_GRADER_IMAGE')
    if not image:
        return {
            'status': 'unavailable',
            'reason': 'quality_grader_image / AUTOBENCH_GRADER_IMAGE not configured',
            'repair': [],
            'passed': 0,
            'scored': 0,
        }
    evidence = output / 'quality' / role
    evidence.mkdir(parents=True)
    cases = []
    for name, prompt, tests in REPAIR_TASKS:
        response = bench.streaming(experiment.template(prompt), 512, experiment.watch)
        raw = response['text'].strip()
        (evidence / f'{name}.txt').write_text(raw + '\n')
        fenced = re.findall(r'```(?:python)?\s*\n(.*?)```', raw, re.S | re.I)
        code = fenced[-1] if fenced else raw
        grade = subprocess.run(
            ['docker', 'run', '--pull', 'never', '--rm', '-i', '--network', 'none',
             '--read-only', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
             '--pids-limit', '32', '--memory', '128m', '--cpus', '1',
             *bench.job_labels(),
             '--entrypoint', '/usr/bin/timeout', image, '20', 'python3', '-I', '-'],
            input=code + '\n\n' + tests + "\nprint('AUTOBENCH_REPAIR_PASS')\n",
            capture_output=True, text=True, timeout=30,
        )
        if grade.returncode in (125, 126, 127):
            return {
                'status': 'unavailable',
                'reason': f'Quality grader image {image} unavailable for {name}: {grade.stderr[-300:]}',
                'repair': cases,
                'passed': sum(case['passed'] for case in cases),
                'scored': len(cases),
            }
        passed = grade.returncode == 0 and grade.stdout.strip() == 'AUTOBENCH_REPAIR_PASS'
        cases.append({'name': name, 'passed': passed, 'returncode': grade.returncode,
                      'diagnostic': grade.stderr[-1000:]})
        write(evidence / 'repair.json', cases)
    return {'status': 'measured', 'repair': cases, 'passed': sum(case['passed'] for case in cases), 'scored': len(cases)}


def short_retrieval(experiment, bench):
    prompt, codes = experiment.skill.document(450, seed=512)
    tokens = experiment.template(prompt)
    row = bench.streaming(tokens, 128, experiment.watch)
    found = re.findall(r'\b[A-Z0-9]{8}\b', row['text'])
    return [{'input_tokens': len(tokens), 'expected_codes': codes, 'observed_codes': found,
             'passed': found == codes and not row.get('truncated'), 'response': row}]


def glb_quality(experiment, bench, output, role, spec):
    """Run the local GLB export validator in a filesystem and network sandbox."""
    evaluator = Path(spec['validator'])
    fixture_cases = json.loads(evaluator.with_name('cases.json').read_text())
    case = next(case for case in fixture_cases if case['id'] == 'crate-42')
    response = bench.streaming(experiment.template(case['prompt']), 4096, experiment.watch)
    report = output / 'quality' / role / 'glb'
    report.mkdir(parents=True)
    (report / 'raw.txt').write_text(response['text'])
    html = re.search(r'<(?:!doctype html|html)\b.*?</html\s*>', response['text'], re.I | re.S)
    if not html:
        return {'passed': False, 'stage': 'complete_html', 'fixture': case['id']}
    page = report / 'asset.html'
    page.write_text(html[0])
    command = [
        'bwrap', '--unshare-all', '--die-with-parent', '--new-session',
        '--ro-bind', '/usr', '/usr', '--symlink', 'usr/bin', '/bin',
        '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
        '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
        '--clearenv', '--setenv', 'HOME', '/tmp', '--setenv', 'PATH', '/usr/bin:/bin',
    ]
    for dependency in ('/etc/fonts', '/etc/ld.so.cache', spec['node'], str(evaluator),
                       *spec['readonly_dependencies']):
        command += ['--ro-bind', dependency, dependency]
    command += ['--bind', str(report), str(report), '--chdir', str(report),
                spec['node'], str(evaluator), str(page), str(report)]
    with (report / 'validator.log').open('w') as log:
        run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240)
    receipt = report / 'validation.json'
    if run.returncode or not receipt.exists():
        return {'passed': None, 'stage': 'grader_infrastructure', 'fixture': case['id'],
                'log': str(report / 'validator.log')}
    scored = json.loads(receipt.read_text())
    outcome = scored.get('outcome')
    passed = None if outcome == 'infrastructure_failure' else bool(
        scored.get('technical_pass') and scored.get('task_pass'))
    return {'passed': passed, 'fixture': case['id'], 'outcome': outcome, 'visual_review_pending': True,
            'receipt': str(receipt)}


def tuning_sweep(experiment, bench, output, config, specs, target_length):
    best = config
    control = experiment.measure(best, 'sweep-control-initial')
    decisions = []
    for spec in specs:
        label = f'sweep-{spec["name"]}'
        trial = {'name': label, 'args': bench.replace_arg(best['args'], spec['flag'], spec['value'])}
        try:
            sample = experiment.measure(trial, label)
        except (RuntimeError, ValueError) as error:
            experiment.watch.check()
            decisions.append({'name': label, 'passed': False, 'error': str(error)})
            write(output / 'sweep.json', decisions)
            continue
        right = experiment.measure(best, label + '-control')
        rate = lambda row: row['prefills'][str(target_length)]['timings']['prompt_per_second']
        texts = lambda row: [sample['text'] for sample in row['samples']]
        controls = [control, right]
        dec_tol = 1.0 - DEFAULT_DELTAS['decode']['delta']
        ttft_tol = 1.0 + DEFAULT_DELTAS['ttft']['delta']
        accepted = (
            texts(sample) == texts(control) == texts(right)
            and sample['memory']['full_benchmark_headroom_passed']
            and all(rate(sample) >= rate(row) * 1.05
                    and sample['c1_decode'] >= row['c1_decode'] * dec_tol
                    and sample['ttft_short_s'] <= row['ttft_short_s'] * ttft_tol
                    for row in controls)
        )
        decisions.append({'name': label, 'passed': accepted, 'arguments': trial['args'],
                          'prefill_toks': rate(sample), 'controls': [rate(row) for row in controls]})
        write(output / 'sweep.json', decisions)
        if accepted:
            best = trial
            control = experiment.measure(best, label + '-retained')
        else:
            control = right
    return {'best_trial': best, 'best_sample': control, 'promotion': 'pending qualification', 'trials': decisions}


def run(job, output):
    if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
        raise RuntimeError('A GPU lease is required (set AUTOBENCH_LEASE via autobench or run under labflow)')
    bench = importlib.import_module('harness.rocm_gguf')
    profile = job['profile']
    ctx = int(profile.get('context_size', 12288))
    run_id = os.environ.get('AUTOBENCH_RUN_ID') or hashlib.sha256(os.fsencode(output.resolve())).hexdigest()[:12]
    server_port = int(profile.get('server_port', 8082))
    bench.BASE = f'http://127.0.0.1:{server_port}'
    platform_kind = detect_platform()
    backend_name = profile.get('backend', 'rocm')
    gpu = profile.get('gpu')
    if backend_name == 'rocm':
        device_flags = docker_device_flags(backend_name, platform_kind=platform_kind)
        device_flags += bench.gpu_env_flags(gpu)
    else:
        device_flags = docker_device_flags(backend_name, gpu=gpu, platform_kind=platform_kind)
    memory_limit = profile.get('memory_limit')
    bench.configure(
        root=output,
        model_root=output.parent,
        ctx=ctx,
        aux=f'autobench-gguf-sensor-{run_id}',
        candidate=f'autobench-gguf-candidate-{run_id}',
    )
    decode = bench.streaming
    short = profile.get('screening_tier') == 'short' and not profile.get('hillclimb')
    tier_plan = resolve_screening_tier(profile)
    if short:
        prefill_lengths = tuple(int(length) for length in (profile.get('prefill_lengths') or (512, 2048)))
    elif profile.get('screening_tier') == 'fast' and not profile.get('hillclimb'):
        prefill_lengths = tier_plan['prefill_lengths']
    elif configured_prefills := profile.get('prefill_lengths'):
        prefill_lengths = tuple(int(length) for length in configured_prefills)
    else:
        prefill_lengths = (4096, 8192)
    decode_tokens = 48 if short else int(profile.get('decode_tokens', 192))
    context_decode_tokens = int(profile.get('context_decode_tokens', 128))
    soak_s = float(profile.get('soak_s', 0))
    power = bench.power()
    bank_root = Path(profile.get('prompt_bank_dir') or ((output.parents[2] if len(output.parents) > 2 else output) / 'prompt-bank'))
    prompt_bank = PromptBank(bank_root)
    tok_key = str(
        (profile.get('baseline') or {}).get('model_sha256')
        or (profile.get('baseline') or {}).get('sha256')
        or Path(profile.get('fixture', 'gguf')).stem
    )[:16]

    def stream(tokens, count, watch, trace=False, ignore_eos=False):
        if count != 1 and not trace and not ignore_eos:
            return decode(tokens, count, watch)
        # A prefill or context-ladder probe may choose EOS before completing its token budget.
        payload = {'prompt': tokens, 'n_predict': count, 'temperature': 0, 'stream': True,
                   'cache_prompt': False, 'ignore_eos': count == 1 or ignore_eos}
        if count == 1 or ignore_eos:
            payload['return_tokens'] = True
        start = time.monotonic()
        first_token = None
        token_times = []
        chunks = []
        final = {}
        with bench.open_watched_request(watch, bench.BASE + '/completion', json.dumps(payload).encode(),
                                        {'Content-Type': 'application/json'}, timeout=1800) as response:
            for line in response:
                watch.check()
                if line.startswith(b'data:'):
                    event = json.loads(line[5:])
                    if event.get('error'):
                        raise RuntimeError(str(event['error']))
                    now_t = time.monotonic() - start
                    if event.get('tokens') or event.get('content'):
                        if first_token is None:
                            first_token = now_t
                        token_times.append(now_t)
                    if trace and event.get('content'):
                        chunks.append(now_t)
                    if event.get('stop'):
                        final = event
        watch.check()
        timings = final.get('timings', {})
        itls = [b - a for a, b in zip(token_times, token_times[1:]) if b >= a]
        if trace:
            if not chunks or not timings.get('predicted_n'):
                raise RuntimeError('Serving probe returned no streamed completion')
            return {'ttft_s': chunks[0], 'chunk_gaps_s': [b - a for a, b in zip(chunks, chunks[1:])],
                    'output_tokens': timings['predicted_n'],
                    'mean_decode_token_s': timings.get('predicted_ms', 0) / (1000 * timings['predicted_n'])}
        if not timings.get('prompt_ms'):
            raise RuntimeError('Prefill probe returned no prompt timing')
        return {
            'timings': timings,
            'ttft_s': first_token,
            'itl_p50_s': percentile(itls, 0.5) if itls else None,
            'itl_p95_s': percentile(itls, 0.95) if itls else None,
        }

    bench.streaming = stream
    image_file = output / 'images.json'
    if image_file.exists():
        images = json.loads(image_file.read_text())
    else:
        images = dict.fromkeys(('baseline', 'candidate'), profile['image'])
    runtime_file = output / 'runtime-paths.json'
    runtimes = json.loads(runtime_file.read_text()) if runtime_file.exists() else {}
    models = json.loads((output / 'models.json').read_text())
    shutil.copyfile(HARNESS / 'memprobe.py', output / 'memprobe.py')
    same_build = (
        not profile.get('hillclimb') and 'candidate' in models
        and Path(models['baseline']).resolve() == Path(models['candidate']).resolve()
        and images['baseline'] == images['candidate']
        and runtimes.get('baseline') == runtimes.get('candidate')
        and job['release']['revision'] == profile['baseline']['revision']
    )
    # A new matched engine/model bracket always gets fresh controls.
    runtime_hashes = {}
    for role, runtime in runtimes.items():
        runtime_hashes[role] = {}
        for path in sorted(Path(runtime).glob('*')):
            if path.is_file() and not path.is_symlink() and (
                path.name == 'llama-server' or '.so' in path.name
            ):
                with path.open('rb') as handle:
                    runtime_hashes[role][path.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    contract = digest({
        'source': job['source'], 'model_revision': job['release']['revision'], 'profile': profile,
        'release_files': job['release'].get('files', []), 'images': images, 'runtime_hashes': runtime_hashes,
        'model_files': {name: [str(Path(path).resolve()), Path(path).stat().st_size,
                               Path(path).stat().st_mtime_ns] for name, path in models.items()},
        'harness': hashlib.sha256((HARNESS / 'rocm_gguf.py').read_bytes()).hexdigest(),
        'adapter': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'workloads': hashlib.sha256((HERE / 'benchmark_workloads.py').read_bytes()).hexdigest(),
        'host': tuple(platform.uname()), 'power': power,
    })
    checkpoints = Checkpoints(output, contract, False, write)

    class Experiment(bench.Experiment):
        def __init__(self):
            self.watch = self.current = None
            self.ordinal = 0
            self.rows = []
            self.prepared = False

        def create(self, name, args, entrypoint, port=False):
            command = ['docker', 'run', '--pull', 'never', '-d', '--name', name,
                       *device_flags,
                       '--label', 'autobench.run=' + run_id,
                       '-v', f'{output}:/models/{output.name}:ro']
            if memory_limit:
                command += ['--memory', str(memory_limit), '--memory-swap', str(memory_limit)]
            if lf_job := os.environ.get('LABFLOW_JOB'):
                command += ['--label', 'labflow.job=' + lf_job]
            image = images['baseline']
            if port:
                image = images[args[1]]
                if runtime := runtimes.get(args[1]):
                    entrypoint = '/prism/llama-server'
                    command += ['-v', f'{runtime}:/prism:ro',
                                '-e', 'LD_LIBRARY_PATH=' + profile.get('runtime_library_path', '/prism:/opt/rocm/lib')]
                if draft := profile.get('draft_model'):
                    command += ['-v', f'{draft}:/weights/draft.gguf:ro']
                command += ['-p', f'127.0.0.1:{server_port}:8080']
                command += ['-v', f'{models[args[1]]}:/weights/model.gguf:ro']
                args = [args[0], '/weights/model.gguf', *args[2:]]
            else:
                command += ['--network', 'none']
            bench.command(*command, '--entrypoint', entrypoint, image, *args)

        def sensor_command(self, path):
            return bench.sensor_command(bench.AUX, images['baseline'], path, [
                '--memory', '2g', '--memory-swap', '2g', *device_flags,
                '-v', f'{output}:/models/{output.name}:ro',
            ])

        def start(self, config):
            self.prepared = False
            return super().start(config)

        def prepare(self):
            super().prepare()
            self.prefills = {}
            self.prefill_hashes = {}
            for length in prefill_lengths:
                label = str(length)

                def _build_exact(target_len: int) -> list[int]:
                    estimate = target_len
                    for _ in range(6):
                        prompt, _ = self.skill.document(estimate, seed=target_len)
                        tokens = self.template(prompt)
                        if len(tokens) >= target_len:
                            return tokens[:target_len]
                        estimate = int(estimate * target_len / max(1, len(tokens))) + 64
                    raise RuntimeError(f'Cannot prepare {target_len} actual input tokens')

                toks, tok_sha, _ = prompt_bank.get_or_build_token_ids(
                    f'llama-{tok_key}', length, _build_exact,
                    metadata={'model': Path(profile.get('fixture', 'model')).name},
                )
                self.prefills[label] = toks
                self.prefill_hashes[label] = tok_sha
            write(output / 'prompts.json', {
                'panel': self.panels, 'short': self.short,
                'prefills': self.prefills, 'prefill_hashes': self.prefill_hashes,
            })

        def measure(self, config, label):
            def phase(name, measure):
                def checked():
                    if bench.power() != power:
                        raise RuntimeError('Power scheme changed before probe set')
                    memory_start = len(self.watch.samples)
                    rows = measure()
                    self.watch.check()
                    if bench.power() != power:
                        raise RuntimeError('Power scheme changed during probe set')
                    return {'rows': rows, 'memory': self.watch.summary(memory_start)}

                return checkpoints.complete(f'{label}/{name}', checked)

            started = time.time()
            memory_start = len(self.watch.samples)
            startup = self.start(config)
            props = {}
            startup_log = ''
            try:
                props = bench.api('/props')
            except Exception:
                pass
            try:
                lp = subprocess.run(['docker', 'logs', bench.CANDIDATE], capture_output=True, text=True, timeout=15)
                startup_log = lp.stdout + lp.stderr
            except Exception:
                pass
            eff_bundle = parse_effective_config_with_provenance(
                props,
                startup_log,
                requested_args=config.get('args'),
                engine='llama.cpp',
                is_moe=bool(profile.get('is_moe') or 'inkling' in str(profile.get('fixture', '')).lower()),
            )
            effective_cfg = eff_bundle['values']
            sys_info = parse_system_info(startup_log)
            self.prepare()
            if soak_s > 0:
                time.sleep(soak_s)
            stream(self.panels[0], 32, self.watch)
            stream(self.short, 8, self.watch)
            sentinel_start = decode(self.panels[0], 64, self.watch, ignore_eos=True)['timings']['predicted_per_second']
            periods = [phase('ttft', lambda: [stream(self.short, 8, self.watch) for _ in range(6)])]

            def decode_panel():
                rows = []
                for index, prompt in enumerate(self.panels, 1):
                    row = decode(prompt, decode_tokens, self.watch, ignore_eos=True)
                    if self.skill.looping(row['text']):
                        raise bench.InvalidOutput(f'Looping output in {label} sample {index}')
                    rows.append(row)
                    bench.log('SAMPLE', label, index, round(row['timings']['predicted_per_second'], 3))
                return rows

            periods.append(phase('decode', decode_panel))
            ttft, samples = (period['rows'] for period in periods)
            prefills = {}
            for length, tokens in self.prefills.items():
                n_tok = int(length)
                if profile.get('screening_tier') == 'fast' and not profile.get('prefill_repeats'):
                    warmups, reps = tier_plan['warmups'], tier_plan['reps']
                else:
                    warmups, reps = reps_for_suite(
                        n_tok,
                        suite_revision=profile.get('suite_revision'),
                        repeats=profile.get('prefill_repeats'),
                    )
                tok_sha = self.prefill_hashes.get(length) or token_ids_sha256(tokens)

                def prefill_set(tokens=tokens, n_tok=n_tok, reps=reps, warmups=warmups, tok_sha=tok_sha):
                    for _ in range(warmups):
                        stream(tokens, 1, self.watch)
                    probes = []
                    for _ in range(reps):
                        p = stream(tokens, context_decode_tokens, self.watch, ignore_eos=True)
                        p['submitted_token_ids_sha256'] = tok_sha
                        probes.append(p)
                    if any(row['timings']['prompt_n'] != n_tok
                           or row['timings'].get('cache_n', 0) for row in probes):
                        raise RuntimeError(f'Unexpected prompt length or cache reuse in {n_tok}-token prefill')
                    return probes

                period = phase(f'prefill-{length}', prefill_set)
                periods.append(period)
                probes = period['rows']
                summary_timings = {
                    'prompt_per_second': statistics.median(row['timings']['prompt_per_second'] for row in probes),
                }
                ttft_vals = [row['ttft_s'] for row in probes if row.get('ttft_s') is not None]
                if ttft_vals:
                    summary_timings['ttft_s'] = statistics.median(ttft_vals)
                itl50_vals = [row['itl_p50_s'] for row in probes if row.get('itl_p50_s') is not None]
                itl95_vals = [row['itl_p95_s'] for row in probes if row.get('itl_p95_s') is not None]
                if itl50_vals:
                    summary_timings['itl_p50_s'] = statistics.median(itl50_vals)
                if itl95_vals:
                    summary_timings['itl_p95_s'] = statistics.median(itl95_vals)
                decode_rates = [
                    row['timings']['predicted_per_second']
                    for row in probes
                    if row['timings'].get('predicted_n', 0) > 1 and row['timings'].get('predicted_per_second')
                ]
                if decode_rates:
                    summary_timings['predicted_per_second'] = statistics.median(decode_rates)
                prefills[length] = {'samples': probes, 'timings': summary_timings, 'memory': period['memory']}
            sentinel_end = decode(self.panels[0], 64, self.watch, ignore_eos=True)['timings']['predicted_per_second']
            sentinel_drift_pct = abs(sentinel_end - sentinel_start) / max(sentinel_start, 1e-9) * 100.0
            memory = self.watch.summary(memory_start)
            for period in periods:
                sample = period['memory']
                memory['gpu_peak_used_mib'] = max(memory['gpu_peak_used_mib'], sample['gpu_peak_used_mib'])
                for key in ('gpu_min_free_mib', 'host_min_available_mib'):
                    memory[key] = min(memory[key], sample[key])
                memory['full_benchmark_headroom_passed'] &= sample['full_benchmark_headroom_passed']
            row = {
                'config': config['name'], 'label': label, 'started_at': started, 'startup_s': startup,
                'c1_decode': statistics.median(r['timings']['predicted_per_second'] for r in samples),
                'samples': samples, 'short_samples': ttft,
                'ttft_short_s': statistics.median(r['ttft_s'] for r in ttft), 'prefills': prefills,
                'power_scheme': power, 'memory': memory, 'ok': True,
                'effective_config': effective_cfg,
                'effective_config_provenance': eff_bundle['provenance'],
                'placement': eff_bundle['placement'],
                'residency_class': eff_bundle['residency_class'],
                'system_info': sys_info,
                'sentinel_start_toks': sentinel_start, 'sentinel_end_toks': sentinel_end,
                'sentinel_drift_pct': round(sentinel_drift_pct, 3),
            }
            self.rows.append(row)
            with (output / 'ledger.jsonl').open('a') as ledger:
                ledger.write(json.dumps(row) + '\n')
            write(output / 'progress.json', {'stage': 'screening', 'last': label, 'completed_runs': len(self.rows)})
            return row

        def serving(self, config, clients, context, prompts):
            serving_args = bench.replace_arg(config['args'], '--parallel', clients)
            serving_args = bench.replace_arg(serving_args, '--ctx-size', clients * context)
            previous_ctx = bench.CTX
            bench.CTX = context
            try:
                self.start({'name': 'serving-' + config['name'], 'args': serving_args})
                slots = bench.api('/slots')
                if len(slots) != clients or any(slot.get('n_ctx') != context for slot in slots):
                    raise RuntimeError('Serving slots do not match configured context')
                self.prepare()
                if any(len(tokens) + 64 > context for tokens in prompts):
                    raise ValueError('Serving request exceeds its slot context')
                barrier = threading.Barrier(clients, timeout=60)

                def request(tokens):
                    barrier.wait()
                    try:
                        return stream(tokens, 64, self.watch, trace=True)
                    except (OSError, RuntimeError) as error:
                        return {'error': str(error)}

                rows, elapsed = [], 0
                with ThreadPoolExecutor(max_workers=clients) as pool:
                    for _ in range(3):
                        start = time.monotonic()
                        rows.extend(pool.map(request, prompts))
                        elapsed += time.monotonic() - start
                self.watch.check()
                if bench.power() != power:
                    raise RuntimeError('Power scheme changed during serving workload')
                good = [row for row in rows if 'error' not in row]
                ttft = [row['ttft_s'] for row in good]
                gaps = [gap for row in good for gap in row['chunk_gaps_s']]
                return {'clients': clients, 'context_per_slot': context, 'requests': rows,
                        'throughput_toks': sum(row['output_tokens'] for row in good) / elapsed,
                        'failures': len(rows) - len(good),
                        'ttft_p50_s': percentile(ttft, .5), 'ttft_p95_s': percentile(ttft, .95),
                        'stream_gap_p50_s': percentile(gaps, .5), 'stream_gap_p95_s': percentile(gaps, .95),
                        'request_mean_token_s_p95': percentile([row['mean_decode_token_s'] for row in good], .95)}
            finally:
                bench.CTX = previous_ctx

    experiment = Experiment()
    experiment.draft_model = profile.get('draft_model')
    is_ik = job.get('source', '').endswith('/ik_llama.cpp')
    extra_cfg_flags = [*profile.get('default_engine_flags', []), *profile.get('engine_flags', [])]
    has_lv = any(str(f) in ('-lv', '--log-verbosity') for f in extra_cfg_flags)
    args = ['--ctx-size', str(bench.CTX), '--parallel', '1', '--jinja',
            *([] if is_ik else ['--slots']),
            '--host', '0.0.0.0', '--port', '8080',
            '--n-gpu-layers', str(profile['gpu_layers']),
            *([] if is_ik else ['--fit', 'off']),
            *([] if is_ik or has_lv else ['-lv', '4']),
            *explicit_perf_flags(profile, is_ik=is_ik),
            *extra_cfg_flags]
    configurations = {name: {'name': name, 'args': ['--model', name, *args]} for name in models}
    write(output / 'environment.json', {'images': images, 'runtimes': runtimes, 'configurations': configurations,
                                        'harness': str(HARNESS / 'rocm_gguf.py'),
                                        'harness_sha256': hashlib.sha256((HARNESS / 'rocm_gguf.py').read_bytes()).hexdigest(),
                                        'power': power, 'contract': contract, 'context_size': bench.CTX,
                                        'prefill_lengths': prefill_lengths,
                                        'decode_tokens': decode_tokens, 'runtime_hashes': runtime_hashes})
    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)

    # Only pause/restore router if neither Labflow nor LocalLease already owns it.
    lease_managed = os.environ.get('AUTOBENCH_LEASE') in ('labflow', 'local') or bool(os.environ.get('LABFLOW_JOB'))
    restore_server = False
    if (not lease_managed) and bench.CONTAINER:
        restore_server = (
            bench.command('docker', 'inspect', bench.CONTAINER, '--format', '{{.State.Running}}').strip()
            == 'true'
        )
    previous_sigterm = signal.signal(signal.SIGTERM, interrupt)
    try:
        if restore_server:
            bench.command('docker', 'stop', '-t', '120', bench.CONTAINER, timeout=140)
        experiment.start_sensor()
        if profile.get('hillclimb'):
            climb(experiment, bench, configurations['baseline'], output, profile.get('quality_screen', True))
            return
        result = measure_screen(profile, lambda arm, label: experiment.measure(configurations[arm], label))
        last_row = experiment.rows[-1] if experiment.rows else {}
        result.update(
            screening_tier='short' if short else 'full',
            same_build=same_build,
            reused_probe_sets=checkpoints.reused,
            cohort_kind=profile.get('cohort_kind', 'strict_same_artifact'),
            os_driver_abi=profile.get('os_driver_abi', 'linux-wsl2-rocm' if platform_kind == 'wsl' else platform_kind),
            residency_class=last_row.get('residency_class', 'residency_unverified'),
        )
        result['config']['requested_args'] = configurations['candidate']['args']
        write(output / 'performance.json', result)
        if profile.get('quality_screen', True):
            result['quality'] = {}
            for role in ('baseline', 'candidate'):
                if same_build and role == 'candidate':
                    break
                experiment.start(configurations[role])
                result['quality'][role] = text_quality(
                    experiment, bench, output, role,
                    grader_image=profile.get('quality_grader_image'),
                )
                experiment.prepare()
                result['quality'][role]['retrieval'] = (
                    short_retrieval(experiment, bench) if short else experiment.long_gate(configurations[role])
                )
                if glb := profile.get('glb_quality'):
                    result['quality'][role]['glb'] = glb_quality(experiment, bench, output, role, glb)
                write(output / 'quality.json', result['quality'])
        if specs := profile.get('tuning_sweep'):
            tuning = tuning_sweep(
                experiment, bench, output, configurations['candidate'], specs, max(prefill_lengths))
            best_sample = tuning.pop('best_sample', None)
            result['tuning'] = tuning
            if best_sample and any(t.get('passed') for t in tuning.get('trials', [])):
                # Report the retained sweep separately from the matched verdict.
                tuned = result['metrics']
                for metric, value in [('decode', best_sample['c1_decode']), ('startup', best_sample['startup_s']),
                                      ('ttft', best_sample['ttft_short_s']),
                                      ('vram_peak_mib', best_sample['memory']['gpu_peak_used_mib'])]:
                    tuned.setdefault(sample_label(metric, None), {})['tuned'] = round(value, 6)
                values = {}
                for group in best_sample['prefills'].values():
                    for rep, probe in enumerate(group['samples'], 1):
                        length = probe['timings']['prompt_n']
                        for point in timing_samples({}, length, rep, probe):
                            values.setdefault(sample_label(point['metric'], length), []).append(point['value'])
                for label, samples in values.items():
                    tuned.setdefault(label, {})['tuned'] = round(statistics.median(samples), 6)
        if serving := profile.get('serving'):
            result['serving'] = {}
            clients = serving['clients']
            if clients not in (2, 4):
                raise ValueError('Serving profile needs two or four slots')
            for role in ('baseline', 'candidate'):
                if same_build and role == 'candidate':
                    break
                experiment.start(configurations[role])
                experiment.prepare()
                prompts = [experiment.panels[index] for index in range(clients)]
                long = experiment.prefills[str(max(prefill_lengths))]
                prompts[-1] = long[:serving['context'] - 64]
                result['serving'][role] = experiment.serving(
                    configurations[role], clients, serving['context'], prompts)
                write(output / 'serving.json', result['serving'])
        if 'quality' in result:
            result['quality_screen_passed'] = all(
                quality_suite_passed(suite) for suite in result['quality'].values()
            )
        write(output / 'result.json', result)
    finally:
        try:
            experiment.close()
        finally:
            try:
                if restore_server:
                    bench.command('docker', 'start', bench.CONTAINER, timeout=60)
            finally:
                signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == '__main__':
    action, job_path, run_path = sys.argv[1:]
    output = Path(run_path)
    {'prepare': prepare, 'run': run}[action](json.loads(Path(job_path).read_text()), output)
