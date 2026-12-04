"""Build the pinned pair before entering the GPU queue."""

import json
from pathlib import Path
import subprocess
import sys


if __name__ == '__main__':
    path, output = map(Path, sys.argv[1:])
    job = json.loads(path.read_text())
    profile = job['profile']
    script = Path(__file__).with_name('maya-build.sh')
    for pin in dict.fromkeys((profile['baseline']['revision'], job['release']['revision'])):
        destination = output / pin
        if saved := profile.get('reuse_builds', {}).get(pin):
            artifacts = Path(saved).resolve(strict=True)
            if not (artifacts / 'build/maya-hy4').is_file():
                raise ValueError(f'Prepared Maya executable missing for {pin}')
            destination.symlink_to(artifacts, target_is_directory=True)
        else:
            subprocess.run([script, pin, destination, profile['fixture']], check=True)
