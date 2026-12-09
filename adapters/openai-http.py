#!/usr/bin/env python3
"""Generic OpenAI-compatible HTTP benchmark adapter (Ollama, vLLM, SGLang, LM Studio, Strata)."""

import json
import os
from pathlib import Path
import statistics
import sys
import time
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from autobench import load_suite
from harness.suites import execute_suite


def probe_once(endpoint, model, prompt, max_tokens, api_key=None, timeout=120):
    payload = {
        'model': model,
        'messages': [{'role': 'user', 'content': prompt}],
        'max_tokens': max_tokens,
        'temperature': 0.0,
        'stream': True,
    }
    headers = {'Content-Type': 'application/json', 'User-Agent': 'autobench-openai-http/1'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    req = Request(endpoint.rstrip('/') + '/v1/chat/completions',
                  data=json.dumps(payload).encode(), headers=headers)
    t0 = time.monotonic()
    first_token_at = None
    chunks = 0
    pieces = []
    usage = {}
    with urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            body = line[5:].strip()
            if body == '[DONE]':
                break
            try:
                event = json.loads(body)
            except ValueError:
                continue
            if event.get('usage'):
                usage = event['usage']
            choices = event.get('choices') or []
            if choices and (choices[0].get('delta') or {}).get('content'):
                content = choices[0]['delta']['content']
                if first_token_at is None:
                    first_token_at = time.monotonic()
                pieces.append(content)
                chunks += 1
    elapsed = time.monotonic() - t0
    ttft = (first_token_at - t0) if first_token_at is not None else elapsed
    tokens = usage.get('completion_tokens') or max(chunks, 1)
    decode_s = max(elapsed - ttft, 1e-6)
    return {
        'text': ''.join(pieces),
        'ttft_s': round(ttft, 4),
        'elapsed_s': round(elapsed, 4),
        'tokens': tokens,
        'token_count_source': 'usage' if usage.get('completion_tokens') else 'chunks_fallback',
        'decode_tok_s': round(tokens / decode_s, 2),
    }


def main():
    if len(sys.argv) < 3:
        raise SystemExit('Usage: openai-http.py <job.json> <attempt_dir>')
    job = json.loads(Path(sys.argv[1]).read_text())
    out_dir = Path(sys.argv[2])
    profile = job.get('profile', {})
    endpoint = profile.get('endpoint') or os.environ.get('AUTOBENCH_OPENAI_ENDPOINT', 'http://127.0.0.1:8080')
    model = profile.get('model') or os.environ.get('AUTOBENCH_OPENAI_MODEL', 'default')
    api_key = os.environ.get('AUTOBENCH_OPENAI_API_KEY')
    repeats = int(profile.get('repeats', 3))
    max_tokens = int(profile.get('max_tokens', 128))
    prompt = profile.get('prompt', 'Write a concise Python function that merges overlapping intervals.')

    samples = [probe_once(endpoint, model, prompt, max_tokens, api_key=api_key) for _ in range(repeats)]
    med_decode = round(statistics.median(s['decode_tok_s'] for s in samples), 2)
    med_ttft = round(statistics.median(s['ttft_s'] for s in samples), 4)
    suite_results = {}
    for suite_name in profile.get('suites', []):
        suite_def = load_suite(suite_name)
        suite_results[suite_name] = execute_suite(
            suite_def,
            query_fn=lambda p, mt: probe_once(endpoint, model, p, mt, api_key=api_key),
        )
    result = {
        'verdict': 'inconclusive',
        'reason': f'OpenAI HTTP screen ({repeats}x) against {endpoint} ({model}): {med_decode} tok/s, TTFT {med_ttft}s.',
        'samples': samples,
        'suites': suite_results,
        'metrics': {
            'Decode (tok/s)': {'matched': med_decode},
            'TTFT (s)': {'matched': med_ttft},
        },
    }
    (out_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
