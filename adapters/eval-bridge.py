#!/usr/bin/env python3
"""External eval harness bridge (lm-eval, evalplus, llama-eval.py) -> autobench result.json."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def _extract_metrics(raw_text, output_file=None):
    data = None
    if output_file and Path(output_file).is_file():
        try:
            data = json.loads(Path(output_file).read_text())
        except (OSError, ValueError):
            data = None
    if data is None:
        for line in reversed(raw_text.splitlines()):
            line = line.strip()
            if line.startswith('{') and line.endswith('}'):
                try:
                    data = json.loads(line)
                    break
                except ValueError:
                    continue
    metrics = {}
    if isinstance(data, dict):
        # Support lm-eval {"results": {task: {metric: val}}} and flat dicts.
        if isinstance(data.get('results'), dict):
            for task, vals in data['results'].items():
                if isinstance(vals, dict):
                    for k, v in vals.items():
                        if isinstance(v, (int, float)) and not k.endswith('_stderr'):
                            metrics[f'{task}/{k}'] = {'matched': round(float(v), 4)}
        else:
            for k, v in data.items():
                if isinstance(v, (int, float)):
                    metrics[k] = {'matched': round(float(v), 4)}
    return metrics


def main():
    if len(sys.argv) < 3:
        raise SystemExit('Usage: eval-bridge.py <job.json> <attempt_dir>')
    job = json.loads(Path(sys.argv[1]).read_text())
    out_dir = Path(sys.argv[2])
    profile = job.get('profile', {})
    eval_cmd = profile.get('eval_cmd')
    if not eval_cmd or not isinstance(eval_cmd, list):
        raise SystemExit('Profile must define eval_cmd as a list of command tokens')
    output_file = out_dir / 'eval-output.json'
    endpoint = profile.get('endpoint') or os.environ.get('AUTOBENCH_OPENAI_ENDPOINT', 'http://127.0.0.1:8080')
    model = profile.get('model') or os.environ.get('AUTOBENCH_OPENAI_MODEL', 'default')
    cmd = [
        str(tok).replace('{endpoint}', endpoint).replace('{model}', model).replace('{output}', str(output_file))
        for tok in eval_cmd
    ]
    env = dict(os.environ, AUTOBENCH_ENDPOINT=endpoint, AUTOBENCH_MODEL=model, AUTOBENCH_EVAL_OUTPUT=str(output_file))
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=int(profile.get('eval_timeout_seconds', 3600)))
    elapsed = round(time.monotonic() - t0, 2)
    (out_dir / 'eval.log').write_text(proc.stdout + '\n' + proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f'eval_cmd exited with code {proc.returncode}; see {out_dir / "eval.log"}')
    metrics = _extract_metrics(proc.stdout, output_file=output_file)
    result = {
        'verdict': 'inconclusive',
        'reason': f'External eval completed in {elapsed}s ({len(metrics)} metrics captured).',
        'eval_cmd': cmd,
        'metrics': metrics,
    }
    (out_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
