"""Temporarily admit only this exact campaign while general Labflow execution is paused."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
state = Path.home() / '.local/state/labflow'
allow = state / 'paused-entrypoints.json'
entry = {'project': str(here), 'command': [sys.executable, str(here / 'run.py')]}

def update(add):
    with (state / '.inkling-campaign-admission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = json.loads(allow.read_text()) if allow.exists() else []
        entries = [item for item in existing if item != entry]
        if add:
            entries.append(entry)
        with tempfile.NamedTemporaryFile(mode='w', dir=state, delete=False) as temp:
            json.dump(entries, temp, indent=2)
            temp.write('\n')
        os.replace(temp.name, allow)

update(True)
try:
    proc = subprocess.run(['labflow', 'run', '--project', str(here), '--objective',
                           'Inkling 16 GiB 128K hill-climb', '--', *entry['command']])
finally:
    update(False)
sys.exit(proc.returncode)
