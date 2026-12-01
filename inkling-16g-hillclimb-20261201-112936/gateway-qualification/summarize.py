"""Reconcile the gateway checks and memory receipt after the on-demand worker exits."""
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
retrieval = []
for target in (65000, 129800):
    path = folder / f'{target}.json'
    if not path.is_file():
        continue
    record = json.loads(path.read_text())
    usage, timings = record['usage'], record['timings']
    passed = (record['answer'] == record['expected'] and timings['cache_n'] == 0
              and target - 40 < usage['prompt_tokens'] < target + 40 and usage['total_tokens'] <= 131072)
    retrieval.append({
        'input': usage['prompt_tokens'], 'prefill': timings['prompt_per_second'],
        'ttft': record['ttft_seconds'], 'passed': passed,
    })
gpu_path = folder / 'gpu-receipt.json'
gpu = json.loads(gpu_path.read_text()) if gpu_path.is_file() else None
pi_path = folder / 'pi-smoke.json'
pi = json.loads(pi_path.read_text()) if pi_path.is_file() else {}
gpu_pass = bool(gpu and gpu['limit_mib'] == 16384 and gpu['peak_board_mib'] < 16384 and gpu['engine_exit'] == 0)
pi_pass = pi.get('exact_file_answer') is True
passed = len(retrieval) == 2 and all(r['passed'] for r in retrieval) and gpu_pass and pi_pass
status = ('Both cold gateway requests returned the exact code. The 16 GiB guard and Pi file-read smoke test passed.'
          if passed else 'The gateway checks did not all pass.')
summary = {'retrieval': retrieval, 'gpu': gpu, 'gpu_pass': gpu_pass, 'pi_pass': pi_pass,
           'passed': passed, 'status': status}
(folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary))
