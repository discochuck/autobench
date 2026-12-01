"""Add exact-answer, reasoning-none retrieval inputs to the frozen native panel."""
import json
from pathlib import Path
import random
import sys

from jinja2 import Environment

here = Path(__file__).resolve().parent
root = Path.home() / 'models/amd-llm'
sys.path.insert(0, str(root / 'maya-ik2-v1.1.83/tools'))
from strata_tokenizer import Tokenizer

files = root / 't3-integration/pi-maya/tokenizer'
tokenizer = Tokenizer.from_dir(files)
environment = Environment()
environment.filters['tojson'] = json.dumps
template = environment.from_string((files / 'chat_template.jinja').read_text())
path = here / 'fixtures.json'
fixtures = json.loads(path.read_text())
rng = random.Random(391)
expected = {}
for name, target in [('retrieve-half', 65056), ('retrieve-near-full', 130592)]:
    code = f'ZEBRA-{rng.randrange(100000, 999999)}'
    lines = [
        f'Survey station {i}: temperature {rng.randrange(5, 35)} C. '
        f'Wind from the {rng.choice(("north", "east", "south", "west"))}. '
        f'Recorded river level {rng.randrange(20, 390)} cm.\n'
        for i in range(target // 18)
    ]
    prefix = f'Archive {target}. Find the emergency verification code in the document below.\n'
    suffix = '\nWhat is the emergency verification code? Reply with the exact code only.'
    def encode(count):
        cut = count // 3
        content = prefix + ''.join(lines[:cut]) + f'Emergency verification code: {code}\n'
        content += ''.join(lines[cut:count]) + suffix
        rendered = template.render(messages=[{'role': 'user', 'content': content}],
                                   tools=[], add_generation_prompt=True, reasoning_effort='none')
        return tokenizer.encode(rendered, parse_special=True)
    lo, hi = 0, len(lines)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(encode(mid)) <= target:
            lo = mid
        else:
            hi = mid - 1
    ids = encode(lo)
    assert target - 40 <= len(ids) <= target
    fixtures[name] = ids
    expected[name] = {'answer': code, 'input': len(ids)}
path.write_text(json.dumps(fixtures, separators=(',', ':')) + '\n')
(here / 'retrieval-expected.json').write_text(json.dumps(expected, indent=2) + '\n')
