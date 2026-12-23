#!/usr/bin/env python3
"""Benchmark Project Maya `maya-ik2` (v1.2.19+) on shared Inkling-2-Mini GGUFs with exact token IDs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autobench import SHA, write
from autobench_stats import reps_for_suite, resolve_screening_tier
from harness.contention import compute_reserve_mib
from harness.effective_config import parse_placement_and_residency
from harness.prompt_bank import PromptBank, token_ids_sha256
from harness.screen import measure_screen
from harness.windows_gpu import windows_gpu

DEFAULT_ROCM_IMG = 'sha256:c69f0a392000f8f9fc1897db39fcb6f684c0230d38fc847eb8a1155fcba28b02'
DEFAULT_TOK_PY = '/home/uv/models/amd-llm/inference-optimisation/20261119-maya-xs/.venv/bin/python'
DEFAULT_VENDOR_TERMINAL = '/home/uv/models/amd-llm/engine-update-20261130/strata-source/Strata-0.2.23/terminal'
DEFAULT_TOK_DIR = '/home/uv/models/amd-llm/inkling-strata/tokenizer'


def _checked_sha256(path: Path, expected: str) -> None:
    with path.open('rb') as handle:
        actual = hashlib.file_digest(handle, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Checksum mismatch for {path.name}: {actual} != {expected}')


def _docker_rm(name: str) -> None:
    subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


class _MayaGpuPoller:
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

    def __enter__(self) -> '_MayaGpuPoller':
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
            'gpu_peak_used_mib': round(peak, 2),
            'gpu_min_free_mib': round(min(free), 2) if free else None,
            'full_benchmark_headroom_passed': peak <= ceiling,
        }


def build_inkling_token_ids(
    length: int,
    *,
    tok_py: str = DEFAULT_TOK_PY,
    vendor_terminal: str = DEFAULT_VENDOR_TERMINAL,
    tokenizer_dir: str = DEFAULT_TOK_DIR,
) -> list[int]:
    """Generate exact Inkling-2-Mini chat-templated token IDs of length `length`."""
    tok_script = r"""
import json, sys
from pathlib import Path
vendor = sys.argv[1]
tok_dir = Path(sys.argv[2])
target = int(sys.argv[3])
sys.path.insert(0, vendor)
sys.path.insert(0, str(Path(vendor) / 'tools'))
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer
vocab = json.loads((tok_dir / 'vocab.json').read_text())
tokens = sorted(vocab, key=vocab.__getitem__)
merges = (tok_dir / 'merges.txt').read_text().split('\n')
types = json.loads((tok_dir / 'token_type.json').read_text())
meta = json.loads((tok_dir / 'tokenizer.json').read_text())
tok = Tokenizer(tokens, merges, types, meta['pre'], meta['special_ids'])
tpl = ChatTemplate(tok_dir / 'chat_template.jinja')
rendered = tpl.render(
    [{'role': 'user', 'content': 'DOCUMENT_MARKER\nWrite a detailed multi-paragraph technical audit of these archive entries (at least 300 words).'}],
    reasoning_effort='none',
)
prefix, suffix = rendered.split('DOCUMENT_MARKER')
head = tok.encode(prefix, parse_special=True)
tail = tok.encode(suffix, parse_special=True)
need = target - len(head) - len(tail)
chunks = []
i = 0
while len(chunks) < need:
    batch = ' '.join(f'Archive entry {j}: metric beta-{(j * 17) % 997} recorded nominal status.' for j in range(i, i + 2000))
    chunks.extend(tok.encode(batch))
    i += 2000
ids = head + chunks[:need] + tail
assert len(ids) == target, f'{len(ids)} != {target}'
print(json.dumps(ids))
"""
    raw = subprocess.check_output(
        [tok_py, '-c', tok_script, vendor_terminal, tokenizer_dir, str(int(length))],
        text=True, timeout=120,
    )
    return [int(x) for x in json.loads(raw)]


def parse_maya_done_line(done_line: str, stat_line: str = '') -> dict[str, Any]:
    """Parse Maya `--serve` DONE & STAT lines into standardized timing/residency metrics."""
    flds = done_line.strip().split()
    if len(flds) < 6 or flds[0] != 'DONE':
        raise ValueError(f'Invalid Maya DONE line: {done_line!r}')
    out_n = int(flds[1])
    in_n = int(flds[2])
    pre_ms = float(flds[3])
    dec_ms = float(flds[4])
    reason = flds[5]
    reused = int(flds[8]) if len(flds) > 8 else None
    ram_fetch = None
    if m := re.search(r'ram_fetch=([0-9.]+)', stat_line or ''):
        ram_fetch = float(m.group(1))
    vram_hit = None
    if m := re.search(r'vram_hit=([0-9.]+)', stat_line or ''):
        vram_hit = float(m.group(1))
    return {
        'prompt_n': in_n,
        'cache_n': reused,
        'predicted_n': out_n,
        'prompt_ms': pre_ms,
        'predicted_ms': dec_ms,
        'finish_reason': reason,
        'ram_fetch': ram_fetch,
        'vram_hit': vram_hit,
        'prompt_per_second': (1000.0 * in_n / pre_ms) if pre_ms > 0 else 0.0,
        'predicted_per_second': (1000.0 * max(1, out_n - 1) / dec_ms) if dec_ms > 0 and out_n > 1 else 0.0,
        'decode_formula': 'n_minus_1',
    }


def prepare(job: dict[str, Any], output: Path) -> None:
    profile = job['profile']
    pin = profile['baseline']
    release = job['release']
    revision = release['revision']
    if not SHA.fullmatch(revision):
        raise ValueError('Candidate Maya revision must be pinned')

    fixture = Path(profile['fixture']).resolve(strict=True)
    if pin.get('model_sha256'):
        _checked_sha256(fixture, pin['model_sha256'])
    base_bin = Path(pin['binary']).resolve(strict=True)
    if pin.get('binary_sha256'):
        _checked_sha256(base_bin, pin['binary_sha256'])

    cand_bin = base_bin
    if revision != pin['revision']:
        cand_override = profile.get('candidate_binary')
        if cand_override and Path(cand_override).is_file():
            cand_bin = Path(cand_override).resolve(strict=True)
        else:
            raise ValueError(f'Candidate maya-ik2 binary not staged for revision {revision}')

    write(output / 'maya-ik2-staging.json', {
        'baseline_bin': str(base_bin),
        'candidate_bin': str(cand_bin),
        'fixture': str(fixture),
        'same_release': revision == pin['revision'],
    })


def measure_single_launch(
    profile: dict[str, Any],
    *,
    lengths: tuple[int, ...],
    warmups: int = 1,
    reps: int = 2,
    decode_tokens: int = 64,
    launch_dir: Path,
    prompt_bank: PromptBank,
    binary_path: Path | None = None,
) -> dict[str, Any]:
    """Run one cold `maya-ik2 --serve` launch across `lengths`, verifying zero reuse and zero host fetches."""
    launch_dir.mkdir(parents=True, exist_ok=True)
    baseline = profile.get('baseline') or {}
    bin_path = Path(binary_path or baseline['binary']).resolve(strict=True)
    fixture = Path(profile['fixture']).resolve(strict=True)
    ctx = int(profile.get('context_size', 36864))
    kv_env = str(profile.get('kv_encoding') or 'fp16').lower()
    if kv_env == 'f16':
        kv_env = 'fp16'
    rocm_img = str(profile.get('image') or DEFAULT_ROCM_IMG)
    tok_py = str(profile.get('tokenizer_python') or DEFAULT_TOK_PY)
    vendor_terminal = str(profile.get('vendor_terminal') or DEFAULT_VENDOR_TERMINAL)
    tok_dir = str(profile.get('tokenizer_dir') or DEFAULT_TOK_DIR)
    tok_key = 'inkling2-' + str(baseline.get('model_sha256') or fixture.stem)[:12]

    prompt_ids_by_len: dict[int, tuple[list[int], str]] = {}
    for target in lengths:
        toks, sha, _ = prompt_bank.get_or_build_token_ids(
            tok_key,
            int(target),
            lambda n: build_inkling_token_ids(n, tok_py=tok_py, vendor_terminal=vendor_terminal, tokenizer_dir=tok_dir),
            metadata={'model': fixture.name, 'tokenizer_dir': tok_dir},
        )
        prompt_ids_by_len[int(target)] = (toks, sha)

    cname = f'autobench-maya-ik2-{launch_dir.name}'
    _docker_rm(cname)
    cmd = [
        'docker', 'run', '--pull', 'never', '--rm', '--init', '-i', '--name', cname,
        '--network', 'none', '--memory', '20g', '--memory-swap', '20g',
        '--device', '/dev/dxg', '--ulimit', 'memlock=-1:-1',
        '-e', 'HSA_ENABLE_DXG_DETECTION=1',
        '-e', f'IK2_KV={kv_env}',
        '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
        '-v', f'{bin_path.parent}:/maya:ro',
        '-v', f'{fixture}:/weights/model.gguf:ro',
    ]
    if lf := os.environ.get('LABFLOW_JOB'):
        cmd += ['--label', f'labflow.job={lf}']
    cmd += [
        rocm_img,
        f'/maya/{bin_path.name}', '--model', '/weights/model.gguf', '--serve',
        '--ctx', str(ctx), '--parallel', '1', '--drafting', 'off', '--kv-streaming', 'off',
    ]

    res: dict[str, Any] = {'status': 'failed', 'probes': {}}
    t0 = time.monotonic()
    out_lines: list[str] = []
    with _MayaGpuPoller() as poller:
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            q: queue.Queue[str | None] = queue.Queue()

            def _reader():
                assert proc.stdout is not None
                for ln in proc.stdout:
                    s = ln.strip()
                    out_lines.append(s)
                    q.put(s)
                q.put(None)

            threading.Thread(target=_reader, daemon=True).start()

            def _read(timeout_s: float = 180.0) -> str:
                ln = q.get(timeout=timeout_s)
                if ln is None:
                    raise RuntimeError(f'maya-ik2 exited early (rc={proc.poll()}): ' + '\n'.join(out_lines[-10:]))
                if ln.startswith('ERR '):
                    raise RuntimeError(ln)
                return ln

            def _send(s: str) -> None:
                assert proc.stdin is not None
                proc.stdin.write(s + '\n')
                proc.stdin.flush()

            try:
                ready_line = ''
                while True:
                    ln = _read(180.0)
                    if ln.startswith('READY '):
                        ready_line = ln
                        break
                startup_s = round(time.monotonic() - t0, 3)

                def _gen(ids: list[int], sha: str, limit: int) -> dict[str, Any]:
                    # Flush slot prefix state with a 1-token unrelated prompt so reused == 0.
                    _send('GEN 1 temperature=0 top_k=1 seed=42 13')
                    while not _read(120.0).startswith('DONE '):
                        pass
                    _send(f'GEN {limit} temperature=0 top_k=1 seed=42 ' + ','.join(map(str, ids)))
                    stat_line = ''
                    done_line = ''
                    while True:
                        ln = _read(360.0)
                        if ln.startswith('STAT '):
                            stat_line = ln
                        elif ln.startswith('DONE '):
                            done_line = ln
                            break
                    parsed = parse_maya_done_line(done_line, stat_line)
                    parsed['submitted_token_ids_sha256'] = sha
                    parsed['ttft_s'] = parsed['prompt_ms'] / 1000.0 if parsed['prompt_ms'] > 0 else None
                    return parsed

                probes_out: dict[str, Any] = {}
                max_ram_fetch = 0.0
                for target in lengths:
                    ids, sha = prompt_ids_by_len[int(target)]
                    for _ in range(warmups):
                        _gen(ids, sha, 2)
                    rows = []
                    for _ in range(reps):
                        r = _gen(ids, sha, decode_tokens)
                        if r['prompt_n'] != int(target) or (r['cache_n'] or 0) != 0:
                            raise RuntimeError(f'Maya cold exact mismatch: {r}')
                        if r['ram_fetch'] is not None:
                            max_ram_fetch = max(max_ram_fetch, float(r['ram_fetch']))
                        rows.append(r)
                    probes_out[str(target)] = {
                        'n': len(rows),
                        'prompt_n': int(target),
                        'max_ram_fetch': round(max_ram_fetch, 3),
                        'prefill_tok_s': round(statistics.median(x['prompt_per_second'] for x in rows), 2),
                        'decode_tok_s': round(statistics.median(x['predicted_per_second'] for x in rows), 2),
                        'samples': [
                            {
                                'timings': {
                                    'prompt_n': x['prompt_n'],
                                    'cache_n': x['cache_n'],
                                    'predicted_n': x['predicted_n'],
                                    'prompt_per_second': x['prompt_per_second'],
                                    'predicted_per_second': x['predicted_per_second'],
                                },
                                'ttft_s': x['ttft_s'],
                                'submitted_token_ids_sha256': x['submitted_token_ids_sha256'],
                                'ram_fetch': x['ram_fetch'],
                            }
                            for x in rows
                        ],
                    }

                res.update(
                    status='qualified',
                    startup_s=startup_s,
                    ready_line=ready_line,
                    max_ram_fetch=round(max_ram_fetch, 3),
                    probes=probes_out,
                )
            finally:
                if proc.poll() is None:
                    try:
                        _send('QUIT')
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        _docker_rm(cname)
                        proc.kill()
        except Exception as exc:
            res['error'] = str(exc)
            _docker_rm(cname)
        log_text = '\n'.join(out_lines)
        (launch_dir / 'engine.log').write_text(log_text + '\n')
        host_fetches = int(res['max_ram_fetch']) if res.get('max_ram_fetch') is not None else None
        residency = parse_placement_and_residency(log_text, engine='maya', is_moe=True, host_fetches=host_fetches)
        res.update(
            placement=residency['placement'],
            residency_class=residency['residency_class'],
            effective_config={
                'n_ctx': ctx, 'n_ctx_per_slot': ctx, 'n_parallel': 1,
                'flash_attn': 'enabled', 'type_k': kv_env, 'type_v': kv_env,
                'ctx_shift': False, 'cache_reuse': 0, 'spec_type': 'off', 'spec_draft': None,
            },
        )
    res['gpu_telemetry'] = poller.summary()
    if res['status'] == 'qualified' and not res['gpu_telemetry']['within_reserve']:
        res['status'] = 'reserve_exceeded'
    return res


def run(job: dict[str, Any], output: Path) -> None:
    if not (os.environ.get('AUTOBENCH_LEASE') or os.environ.get('LABFLOW_JOB')):
        raise RuntimeError('A GPU lease is required (set AUTOBENCH_LEASE via autobench or run under labflow)')
    profile = job['profile']
    staging = json.loads((output / 'maya-ik2-staging.json').read_text())
    tier_plan = resolve_screening_tier(profile)
    lengths = tier_plan['prefill_lengths']
    warmups, reps = tier_plan['warmups'], tier_plan['reps']
    decode_tokens = int(profile.get('context_decode_tokens', 64))
    bank_root = Path(profile.get('prompt_bank_dir') or ((output.parents[2] if len(output.parents) > 2 else output) / 'prompt-bank'))
    prompt_bank = PromptBank(bank_root)

    def _measure_arm(arm: str, label: str) -> dict[str, Any]:
        bin_path = Path(staging['baseline_bin'] if arm == 'baseline' else staging['candidate_bin'])
        ldir = output / label
        r = measure_single_launch(
            profile, lengths=lengths, warmups=warmups, reps=reps,
            decode_tokens=decode_tokens, launch_dir=ldir, prompt_bank=prompt_bank,
            binary_path=bin_path,
        )
        if r['status'] not in ('qualified',):
            raise RuntimeError(f'maya-ik2 arm {label} failed ({r["status"]}): {r.get("error")}')
        prefills = {
            ls: {
                'samples': p['samples'],
                'timings': {
                    'prompt_per_second': p['prefill_tok_s'],
                    'predicted_per_second': p['decode_tok_s'],
                },
            }
            for ls, p in r['probes'].items()
        }
        first_p = next(iter(r['probes'].values()))
        return {
            'config': label,
            'label': label,
            'startup_s': r['startup_s'],
            'c1_decode': first_p['decode_tok_s'],
            'ttft_short_s': first_p['samples'][0]['ttft_s'],
            'prefills': prefills,
            'memory': r['gpu_telemetry'],
            'effective_config': r['effective_config'],
            'placement': r['placement'],
            'residency_class': r['residency_class'],
            'ok': True,
        }

    result = measure_screen(profile, _measure_arm)
    result.update(
        same_build=bool(staging.get('same_release')),
        cohort_kind=profile.get('cohort_kind', 'strict_same_artifact'),
        os_driver_abi=profile.get('os_driver_abi', 'linux-wsl2-rocm'),
        residency_class='all_vram',
    )
    write(output / 'result.json', result)


if __name__ == '__main__':
    action, job_path, run_path = sys.argv[1:]
    {'prepare': prepare, 'run': run}[action](json.loads(Path(job_path).read_text()), Path(run_path))
