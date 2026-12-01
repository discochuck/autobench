import json
import random
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path.home() / "models/amd-llm/t3-integration/pi-maya"), str(Path.home() / 'models/amd-llm/maya-ik2-v1.1.83/tools')]
from support import MODEL, PORT, TOKEN
from strata_tokenizer import Tokenizer

tokenizer = Tokenizer.from_dir(Path.home() / "models/amd-llm/t3-integration/pi-maya/tokenizer")
rng = random.Random(391)
for target in (65000, 129800):
    code = f'ZEBRA-{rng.randrange(100000, 999999)}'
    lines = [
        f'Survey station {i}: temperature {rng.randrange(5, 35)} C. Wind from the {rng.choice(("north", "east", "south", "west"))}. Recorded river level {rng.randrange(20, 390)} cm.\n'
        for i in range(target // 21)
    ]
    prefix = f'Archive {target}. Find the emergency verification code in the document below.\n'
    suffix = '\nWhat is the emergency verification code? Reply with the exact code only.'
    lo, hi = 0, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cut = mid // 3
        prompt = prefix + ''.join(lines[:cut]) + f'Emergency verification code: {code}\n' + ''.join(lines[cut:mid]) + suffix
        if len(tokenizer.encode(prompt)) <= target:
            lo = mid
        else:
            hi = mid - 1
    cut = lo // 3
    prompt = prefix + ''.join(lines[:cut]) + f'Emergency verification code: {code}\n' + ''.join(lines[cut:lo]) + suffix
    data = dict(model=MODEL, messages=[dict(role='user', content=prompt)], max_tokens=32,
                temperature=0, reasoning_effort='none', stream=True,
                stream_options=dict(include_usage=True))
    request = Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(data).encode(),
                      {'Authorization': 'Bearer ' + TOKEN, 'Content-Type': 'application/json'})
    started = time.monotonic()
    output, first, usage, timings = [], None, None, None
    print(f'Submitting {target} token probe', flush=True)
    with urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]':
                continue
            event = json.loads(line[6:])
            if event.get('error'):
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            timings = event.get('timings') or timings
            for choice in event.get('choices', []):
                piece = choice.get('delta', {}).get('content')
                if piece:
                    first = first or time.monotonic()
                    output.append(piece)
    answer = ''.join(output).strip()
    receipt = dict(target=target, expected=code, answer=answer, usage=usage, timings=timings,
                   ttft_seconds=first-started if first else None, elapsed_seconds=time.monotonic()-started)
    (HERE / f'{target}.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)
