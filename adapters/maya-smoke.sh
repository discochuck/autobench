#!/usr/bin/env bash
set -euo pipefail

# This pack contains absolute shard paths, so mount it at its host path.
fixture=$1
out=$2
engine=${3:-"$fixture/build/maya-hy4"}
max_context=${4:-4096}
test -n "${LABFLOW_JOB:-}"
image=$(docker image inspect local/maya-hy4-build:roc72 --format '{{.Id}}')
printf '%s\n' "$image" > "$out/image.txt"
sha256sum "$engine" "$fixture/prompt.ids" > "$out/inputs.sha256"
cp "$fixture/SHA256SUMS" "$out/expected-weights.sha256"
uname -a > "$out/host.txt"

docker run --pull never --rm --init --network none --memory 19g --memory-swap 19g \
    --device /dev/dxg --label "autobench.labflow-job=$LABFLOW_JOB" -e HSA_ENABLE_DXG_DETECTION=1 \
    -v /usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro \
    -v "$fixture:$fixture:ro" -v "$engine:/autobench-engine:ro" \
    "$image" /autobench-engine --pack "$fixture/maya-hy4" --gpus 0 --max-context "$max_context" \
    --chunk 256 --reserve-gb 1.5 --kv auto --vision off \
    --ids "@$fixture/prompt.ids" --gen 12 > "$out/tokens.log" 2> "$out/engine.log"

PYTHONPATH="$fixture/source/tools" "$fixture/.venv/bin/python" - "$fixture" "$out" <<'PY'
from pathlib import Path
import re
import sys

from strata_tokenizer import Tokenizer

fixture, output = map(Path, sys.argv[1:])
tokens = (output / 'tokens.log').read_text().splitlines()[-1]
answer = Tokenizer.from_dir(fixture / 'maya-hy4/tokenizer').decode(list(map(int, tokens.split(','))))
(output / 'answer.txt').write_text(answer + '\n')
if not re.search(r'\b42\b', answer):
    raise SystemExit('Expected arithmetic answer 42')
PY
