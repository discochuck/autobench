"""Quality regression checks: llama-perplexity KLD, n_probs logprob diff, greedy divergence, and NIAH matrix."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import string
import subprocess
from typing import Any, Callable

DEFAULT_KLD_MEAN_MAX = 0.005
DEFAULT_TOP1_DROP_PP_MAX = 0.5
DEFAULT_PPL_RATIO_MAX = 1.005

# 20 fixed prompts for n_probs logprob comparison on engines without llama-perplexity
QUALITY_NPROBS_PROMPTS: tuple[str, ...] = (
    'Explain why hash tables degrade to O(n) lookup under adversarial collisions.',
    'Write a Python function to compute the longest increasing subsequence length in O(n log n).',
    'Summarize the difference between SQL INNER JOIN, LEFT JOIN, and FULL OUTER JOIN.',
    'Convert the decimal number 4095 into hexadecimal and binary, showing each step.',
    'List three causes of TCP head-of-line blocking and how QUIC mitigates them.',
    'Given a sorted array of integers, describe binary search invariants to avoid off-by-one errors.',
    'What is the role of the KV cache during autoregressive transformer decoding?',
    'Explain how flash attention reduces HBM reads without changing mathematical attention outputs.',
    'Write a concise bash pipeline to count unique IP addresses in an access log.',
    'Contrast cooperative multitasking with preemptive thread scheduling in operating systems.',
    'Explain why floating-point addition is not associative and give a concrete counterexample.',
    'Describe how SQLite WAL mode allows concurrent readers while a writer appends frames.',
    'Give an example of a deadlock involving two mutexes and show how lock ordering prevents it.',
    'What is the difference between precision, recall, and F1 score in binary classification?',
    'Explain why log-ratio confidence intervals are preferred for comparing throughput ratios.',
    'Describe the memory layout differences between row-major and column-major matrices.',
    'How does copy-on-write fork interact with reference-counted objects in CPython?',
    'Summarize how HTTP Range requests enable resumable file downloads with SHA-256 verification.',
    'Explain the difference between SIGTERM and SIGKILL and why process groups matter.',
    'Describe how two one-sided tests (TOST) distinguish equivalence from an underpowered null.',
)


def corpus_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_llama_perplexity_kld(output: str) -> dict[str, Any]:
    """Parse llama-perplexity --kl-divergence output into structured quality metrics.

    Handles both legacy `+/-` formatting and stock perplexity.cpp:1919,1986 colon-delimited
    `Mean PPL(Q)/PPL(base) : X ± Y` and `Same top p: X ± Y %` output.
    """
    res: dict[str, Any] = {
        'kld_mean': None,
        'kld_p99': None,
        'top1_agreement': None,
        'ppl_base': None,
        'ppl_candidate': None,
        'ppl_ratio': None,
        'completed_chunks': None,
        'scored_positions': None,
    }
    if m := re.search(r'Mean\s+KLD:\s*([0-9.eE+-]+)', output, re.I):
        res['kld_mean'] = float(m.group(1))
    if m := re.search(r'99%\s+quantile:\s*([0-9.eE+-]+)', output, re.I):
        res['kld_p99'] = float(m.group(1))
    elif m := re.search(r'p99\s*KLD[:=]\s*([0-9.eE+-]+)', output, re.I):
        res['kld_p99'] = float(m.group(1))
    if m := re.search(
        r'Same\s+top\s+(?:p|1)\s*:\s*([0-9.]+)(?:\s*(?:±|\+/-)\s*[0-9.]+)?\s*%',
        output,
        re.I,
    ):
        res['top1_agreement'] = round(float(m.group(1)) / 100.0, 6)
    if m := re.search(r'Final\s+estimate:\s*PPL\s*=\s*([0-9.]+)', output, re.I):
        res['ppl_candidate'] = float(m.group(1))
    if m := re.search(r'Base\s+PPL\s*[:=]\s*([0-9.]+)', output, re.I):
        res['ppl_base'] = float(m.group(1))
    elif m := re.search(r'Mean\s+PPL\(Q\)\s*=\s*([0-9.]+).*?Mean\s+PPL\(base\)\s*=\s*([0-9.]+)', output, re.I | re.S):
        res['ppl_candidate'] = float(m.group(1))
        res['ppl_base'] = float(m.group(2))
    if m := re.search(r'Mean\s+PPL\(Q\)/PPL\(base\)\s*[:=]\s*([0-9.eE+-]+)', output, re.I):
        res['ppl_ratio'] = round(float(m.group(1)), 6)
    elif res['ppl_base'] and res['ppl_candidate'] and res['ppl_base'] > 0:
        res['ppl_ratio'] = round(res['ppl_candidate'] / res['ppl_base'], 6)
    if m := re.search(r'Scored\s+positions\s*[:=]\s*(\d+)', output, re.I):
        res['scored_positions'] = int(m.group(1))
    chunk_nums = [int(c) for c in re.findall(r'^\s*(\d+)\s+[0-9.]+\s*(?:±|\+/-)', output, re.M)]
    if chunk_nums:
        res['completed_chunks'] = max(chunk_nums)
    return res


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def judge_kld(
    metrics: dict[str, Any],
    *,
    kld_mean_max: float = DEFAULT_KLD_MEAN_MAX,
    top1_drop_pp_max: float = DEFAULT_TOP1_DROP_PP_MAX,
    ppl_ratio_max: float | None = None,
    baseline_top1: float = 1.0,
    require_complete: bool = False,
    mandatory_metrics: tuple[str, ...] = ('kld_mean', 'top1_agreement'),
    expected_scored_positions: int | None = None,
    expected_scored_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    completeness_errors: list[str] = []

    for key in mandatory_metrics:
        if not _is_finite_num(metrics.get(key)):
            completeness_errors.append(f'missing or non-finite mandatory metric: {key}')
    if expected_scored_positions is not None:
        obs_pos = metrics.get('scored_positions')
        if obs_pos != expected_scored_positions:
            completeness_errors.append(
                f'scored_positions {obs_pos} != expected {expected_scored_positions}'
            )
    if expected_scored_manifest_sha256 is not None:
        obs_sha = metrics.get('scored_manifest_sha256')
        if obs_sha != expected_scored_manifest_sha256:
            completeness_errors.append('scored_manifest_sha256 mismatch or missing')

    kld_m = metrics.get('kld_mean')
    top1 = metrics.get('top1_agreement')
    ppl_ratio = metrics.get('ppl_ratio')
    if _is_finite_num(kld_m) and float(kld_m) > kld_mean_max:
        reasons.append(f'mean KLD {float(kld_m):.5f} > {kld_mean_max:.5f}')
    if _is_finite_num(top1):
        drop_pp = (baseline_top1 - float(top1)) * 100.0
        if drop_pp > top1_drop_pp_max:
            reasons.append(f'top-1 agreement dropped {drop_pp:.2f}pp > {top1_drop_pp_max:.2f}pp')
    if ppl_ratio_max is not None and _is_finite_num(ppl_ratio) and float(ppl_ratio) > ppl_ratio_max:
        reasons.append(f'PPL ratio {float(ppl_ratio):.5f} > {ppl_ratio_max:.5f}')

    complete = not completeness_errors
    if require_complete and not complete:
        reasons.extend(completeness_errors)

    thresholds: dict[str, Any] = {'kld_mean_max': kld_mean_max, 'top1_drop_pp_max': top1_drop_pp_max}
    if ppl_ratio_max is not None:
        thresholds['ppl_ratio_max'] = ppl_ratio_max
    return {
        **metrics,
        'thresholds': thresholds,
        'complete': complete,
        'completeness_errors': completeness_errors,
        'regressed': bool(reasons),
        'passed': complete and not reasons,
        'reasons': reasons,
    }


def run_kld_check(
    baseline_cmd_prefix: list[str],
    candidate_cmd_prefix: list[str],
    corpus_path: str | Path,
    work_dir: str | Path,
    *,
    kld_mean_max: float = DEFAULT_KLD_MEAN_MAX,
    top1_drop_pp_max: float = DEFAULT_TOP1_DROP_PP_MAX,
    ppl_ratio_max: float | None = None,
    require_complete: bool = False,
    mandatory_metrics: tuple[str, ...] = ('kld_mean', 'top1_agreement'),
    expected_scored_positions: int | None = None,
    expected_scored_manifest_sha256: str | None = None,
    receipt_path: str | Path | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Run llama-perplexity --kl-divergence-base then --kl-divergence via injectable runner."""
    run = runner or (lambda cmd, **kw: subprocess.run(cmd, capture_output=True, text=True, check=False, **kw))
    corpus = Path(corpus_path)
    out = Path(work_dir)
    out.mkdir(parents=True, exist_ok=True)
    logits_file = out / 'baseline.kld'
    c_sha = corpus_sha256(corpus)

    base_cmd = [*baseline_cmd_prefix, '-f', str(corpus), '--kl-divergence-base', str(logits_file)]
    try:
        p1 = run(base_cmd, timeout=1800)
    except (OSError, subprocess.SubprocessError) as exc:
        return {'status': 'unavailable', 'reason': f'llama-perplexity baseline failed: {exc}', 'corpus_sha256': c_sha}
    if p1.returncode != 0:
        return {
            'status': 'unavailable',
            'reason': f'llama-perplexity baseline exited {p1.returncode}: {(p1.stderr or p1.stdout)[-300:]}',
            'corpus_sha256': c_sha,
        }

    cand_cmd = [*candidate_cmd_prefix, '-f', str(corpus), '--kl-divergence-base', str(logits_file), '--kl-divergence']
    try:
        p2 = run(cand_cmd, timeout=1800)
    except (OSError, subprocess.SubprocessError) as exc:
        return {'status': 'unavailable', 'reason': f'llama-perplexity candidate failed: {exc}', 'corpus_sha256': c_sha}
    if p2.returncode != 0:
        return {
            'status': 'unavailable',
            'reason': f'llama-perplexity candidate exited {p2.returncode}: {(p2.stderr or p2.stdout)[-300:]}',
            'corpus_sha256': c_sha,
        }

    parsed = parse_llama_perplexity_kld((p2.stdout or '') + '\n' + (p2.stderr or ''))
    if receipt_path is not None:
        rp = Path(receipt_path)
        if rp.is_file():
            try:
                receipt = json.loads(rp.read_text())
                if isinstance(receipt, dict):
                    for key in ('scored_positions', 'scored_manifest_sha256', 'completed_chunks'):
                        if key in receipt and receipt[key] is not None:
                            parsed[key] = receipt[key]
            except (OSError, ValueError):
                pass
    judged = judge_kld(
        parsed,
        kld_mean_max=kld_mean_max,
        top1_drop_pp_max=top1_drop_pp_max,
        ppl_ratio_max=ppl_ratio_max,
        require_complete=require_complete,
        mandatory_metrics=mandatory_metrics,
        expected_scored_positions=expected_scored_positions,
        expected_scored_manifest_sha256=expected_scored_manifest_sha256,
    )
    judged['status'] = 'measured' if (judged['complete'] or not require_complete) else 'incomplete'
    judged['corpus_sha256'] = c_sha
    return judged


def compare_logprobs_nprobs(
    baseline_steps: list[list[dict[str, Any]]],
    candidate_steps: list[list[dict[str, Any]]],
    *,
    top1_drop_pp_max: float = DEFAULT_TOP1_DROP_PP_MAX,
) -> dict[str, Any]:
    """Compare n_probs=10 top-k logprobs across fixed prompts (for engines without llama-perplexity).

    Each element of baseline_steps/candidate_steps is a list of token-step dicts:
    {'top_logprobs': [{'token': str, 'logprob': float}, ...]}
    """
    n_total = 0
    n_top1_same = 0
    abs_deltas: list[float] = []
    truncated = len(baseline_steps) != len(candidate_steps)
    for b_seq, c_seq in zip(baseline_steps, candidate_steps):
        if len(b_seq) != len(c_seq):
            truncated = True
        for b_step, c_step in zip(b_seq, c_seq):
            b_top = b_step.get('top_logprobs') or []
            c_top = c_step.get('top_logprobs') or []
            if not b_top or not c_top:
                continue
            n_total += 1
            if b_top[0].get('token') == c_top[0].get('token'):
                n_top1_same += 1
            b_map = {item['token']: float(item['logprob']) for item in b_top if 'token' in item and 'logprob' in item}
            c_map = {item['token']: float(item['logprob']) for item in c_top if 'token' in item and 'logprob' in item}
            for tok in set(b_map) & set(c_map):
                abs_deltas.append(abs(b_map[tok] - c_map[tok]))
    if n_total == 0:
        return {'status': 'unavailable', 'tier': 'diagnostic_only', 'tier2_eligible': False, 'reason': 'no comparable n_probs steps'}
    top1 = n_top1_same / n_total
    drop_pp = (1.0 - top1) * 100.0
    mean_d = statistics.mean(abs_deltas) if abs_deltas else 0.0
    p95_d = sorted(abs_deltas)[int(0.95 * (len(abs_deltas) - 1))] if abs_deltas else 0.0
    return {
        'status': 'measured' if not truncated else 'incomplete',
        'tier': 'diagnostic_only',
        'tier2_eligible': False,
        'truncated': truncated,
        'steps_compared': n_total,
        'top1_agreement': round(top1, 6),
        'mean_abs_delta_logprob': round(mean_d, 6),
        'p95_abs_delta_logprob': round(p95_d, 6),
        'regressed': drop_pp > top1_drop_pp_max,
        'reasons': [f'top-1 agreement dropped {drop_pp:.2f}pp > {top1_drop_pp_max:.2f}pp'] if drop_pp > top1_drop_pp_max else [],
    }


def greedy_first_divergence(baseline_texts: list[str], candidate_texts: list[str]) -> list[dict[str, Any]]:
    """Record first character/word divergence index per prompt (informational only; never fails)."""
    report: list[dict[str, Any]] = []
    for idx, (b, c) in enumerate(zip(baseline_texts, candidate_texts)):
        if b == c:
            report.append({'prompt_index': idx, 'identical': True, 'first_char_diff': None, 'first_word_diff': None})
            continue
        char_i = next((i for i, (ca, cb) in enumerate(zip(b, c)) if ca != cb), min(len(b), len(c)))
        bw, cw = b.split(), c.split()
        word_i = next((i for i, (wa, wb) in enumerate(zip(bw, cw)) if wa != wb), min(len(bw), len(cw)))
        report.append({'prompt_index': idx, 'identical': False, 'first_char_diff': char_i, 'first_word_diff': word_i})
    return report


def build_niah_prompt(
    context_length: int,
    depth: float,
    *,
    needle_template: str = 'The secret project verification code is {code}.',
    question: str = 'What is the secret project verification code? Reply with only the code.',
    seed: int = 1337,
) -> tuple[str, str]:
    """Build deterministic NIAH prompt placing a unique needle at fractional `depth`."""
    rng = random.Random(f'{seed}:{context_length}:{depth:.3f}')
    code = ''.join(rng.choices(string.ascii_uppercase + string.digits, k=8))
    filler_vocab = (
        'alpha', 'beacon', 'circuit', 'delta', 'epoch', 'frame', 'graph', 'horizon',
        'index', 'kernel', 'lattice', 'matrix', 'node', 'orbit', 'packet', 'quartz',
        'router', 'signal', 'tensor', 'vector', 'window', 'zenith',
    )
    n_words = max(40, int(context_length / 1.5))
    words = [rng.choice(filler_vocab) for _ in range(n_words)]
    insert_at = max(0, min(len(words), int(len(words) * depth)))
    needle = needle_template.format(code=code)
    words.insert(insert_at, f'. {needle} ')
    prompt = f'[niah {context_length}@{depth:.2f}] ' + ' '.join(words) + f'\n\n{question}'
    return prompt, code


def niah_lengths_for_ctx(allocated_ctx: int) -> list[int]:
    """Return tier-specific NIAH prompt lengths leaving >=64 tokens decode headroom."""
    if allocated_ctx <= 36864:
        return [8192, 32768]
    if allocated_ctx <= 65536:
        return [8192, 32768, 64512]
    return [8192, 32768, 65536, 128000]


def normalize_niah_answer(text: str) -> str:
    """Normalize a NIAH answer for strict exact code comparison."""
    cleaned = re.sub(r'^[\s`"\'.,:;!?()\[\]]+|[\s`"\'.,:;!?()\[\]]+$', '', str(text or ''))
    return cleaned.strip().upper()


def run_niah_matrix(
    query_fn: Callable[[str], str],
    suite: dict[str, Any],
    *,
    seed: int = 1337,
    exact_match: bool = False,
    tokenize_fn: Callable[[str], list[int]] | None = None,
    allocated_ctx: int | None = None,
) -> list[dict[str, Any]]:
    """Execute suites/niah.toml across depths x context_lengths."""
    depths = [float(d) for d in suite.get('depths', [0.1, 0.5, 0.9])]
    if allocated_ctx is not None:
        lengths = niah_lengths_for_ctx(allocated_ctx)
    else:
        lengths = [int(l) for l in suite.get('context_lengths', [8192, 32768])]
    needle_tpl = suite.get('needle_template', 'The secret project verification code is {code}.')
    question = suite.get('question', 'What is the secret project verification code? Reply with only the code.')
    rows: list[dict[str, Any]] = []
    for length in lengths:
        for depth in depths:
            prompt, code = build_niah_prompt(
                length, depth, needle_template=needle_tpl, question=question, seed=seed
            )
            actual_tokens: int | None = None
            if tokenize_fn is not None:
                actual_tokens = len(tokenize_fn(prompt))
            answer = str(query_fn(prompt) or '')
            if exact_match:
                passed = normalize_niah_answer(answer) == code.upper()
            else:
                passed = code in answer
            rows.append({
                'length': length,
                'actual_tokens': actual_tokens,
                'depth': depth,
                'expected': code,
                'observed': answer.strip()[:64],
                'exact_match': exact_match,
                'passed': passed,
            })
    return rows


def build_kld_receipt(
    corpus_path: str | Path,
    *,
    completed_chunks: int,
    n_ctx: int = 512,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute a deterministic Tier 2 completeness receipt from chunk count and context window."""
    c_sha = corpus_sha256(corpus_path)
    per_chunk = max(0, int(n_ctx) - 1 - (int(n_ctx) // 2))
    scored_positions = max(0, int(completed_chunks)) * per_chunk
    manifest_payload = json.dumps(
        {
            'corpus_sha256': c_sha,
            'n_ctx': int(n_ctx),
            'completed_chunks': int(completed_chunks),
            'scored_positions': scored_positions,
        },
        sort_keys=True,
    ).encode('utf-8')
    receipt = {
        'schema_version': 1,
        'corpus_sha256': c_sha,
        'n_ctx': int(n_ctx),
        'completed_chunks': int(completed_chunks),
        'positions_per_chunk': per_chunk,
        'scored_positions': scored_positions,
        'scored_manifest_sha256': hashlib.sha256(manifest_payload).hexdigest(),
    }
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def _default_runner(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


def run_tier2_quality_gate(
    *,
    baseline_perplexity_cmd: list[str],
    candidate_perplexity_cmd: list[str],
    corpus_path: str | Path,
    work_dir: str | Path,
    n_ctx: int = 512,
    kld_mean_max: float = DEFAULT_KLD_MEAN_MAX,
    top1_drop_pp_max: float = DEFAULT_TOP1_DROP_PP_MAX,
    ppl_ratio_max: float = DEFAULT_PPL_RATIO_MAX,
    niah_query_fn: Callable[[str], str] | None = None,
    niah_tokenize_fn: Callable[[str], list[int]] | None = None,
    niah_suite: dict[str, Any] | None = None,
    allocated_ctx: int | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """Run automated Tier 2 quality qualification: teacher-forced KLD + optional exact NIAH matrix."""
    run = runner or _default_runner
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    corpus = Path(corpus_path)
    if not corpus.is_file():
        return {'status': 'unavailable', 'passed': False, 'reason': f'Missing KLD corpus: {corpus}'}

    logits_file = wd / 'baseline.logits'
    c_sha = corpus_sha256(corpus)
    base_cmd = [*baseline_perplexity_cmd, '-f', str(corpus), '-c', str(int(n_ctx)), '--kl-divergence-base', str(logits_file)]
    try:
        p1 = run(base_cmd, timeout=1800)
    except (OSError, subprocess.SubprocessError) as exc:
        return {'status': 'unavailable', 'passed': False, 'reason': f'Baseline llama-perplexity failed: {exc}', 'corpus_sha256': c_sha}
    if p1.returncode != 0 or not logits_file.is_file():
        return {
            'status': 'unavailable',
            'passed': False,
            'reason': f'Baseline llama-perplexity exited {p1.returncode}: {(p1.stderr or p1.stdout)[-400:]}',
            'corpus_sha256': c_sha,
        }

    cand_cmd = [*candidate_perplexity_cmd, '-f', str(corpus), '-c', str(int(n_ctx)), '--kl-divergence-base', str(logits_file), '--kl-divergence']
    try:
        p2 = run(cand_cmd, timeout=1800)
    except (OSError, subprocess.SubprocessError) as exc:
        return {'status': 'unavailable', 'passed': False, 'reason': f'Candidate llama-perplexity failed: {exc}', 'corpus_sha256': c_sha}
    if p2.returncode != 0:
        return {
            'status': 'unavailable',
            'passed': False,
            'reason': f'Candidate llama-perplexity exited {p2.returncode}: {(p2.stderr or p2.stdout)[-400:]}',
            'corpus_sha256': c_sha,
        }

    raw_out = (p2.stdout or '') + '\n' + (p2.stderr or '')
    parsed = parse_llama_perplexity_kld(raw_out)
    chunks = int(parsed.get('completed_chunks') or 0)
    receipt_path = wd / 'kld-receipt.json'
    receipt = build_kld_receipt(corpus, completed_chunks=chunks, n_ctx=n_ctx, output_path=receipt_path)
    parsed['scored_positions'] = receipt['scored_positions']
    parsed['scored_manifest_sha256'] = receipt['scored_manifest_sha256']

    kld_result = judge_kld(
        parsed,
        kld_mean_max=kld_mean_max,
        top1_drop_pp_max=top1_drop_pp_max,
        ppl_ratio_max=ppl_ratio_max,
        require_complete=True,
        expected_scored_positions=max(1, receipt['scored_positions']) if chunks > 0 else 1,
        expected_scored_manifest_sha256=receipt['scored_manifest_sha256'],
    )
    kld_result['status'] = 'measured' if kld_result['complete'] else 'incomplete'
    kld_result['corpus_sha256'] = c_sha
    kld_result['receipt'] = receipt

    niah_rows: list[dict[str, Any]] | None = None
    niah_passed = True
    if niah_query_fn is not None:
        suite_cfg = niah_suite or {'depths': [0.1, 0.5, 0.9]}
        niah_rows = run_niah_matrix(
            niah_query_fn,
            suite_cfg,
            exact_match=True,
            tokenize_fn=niah_tokenize_fn,
            allocated_ctx=allocated_ctx,
        )
        niah_passed = bool(niah_rows) and all(bool(r.get('passed')) for r in niah_rows)

    passed = bool(kld_result.get('passed')) and niah_passed
    out = {
        'status': 'quality_qualified' if passed else ('failed' if kld_result.get('complete') else 'incomplete'),
        'passed': passed,
        'kld': kld_result,
        'niah': niah_rows,
        'niah_passed': niah_passed if niah_rows is not None else None,
        'receipt_path': str(receipt_path),
    }
    (wd / 'quality-gate-result.json').write_text(json.dumps(out, indent=2) + '\n')
    return out
