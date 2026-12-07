"""Stage the installed and candidate Prism ROCm release archives."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from autobench import SHA, write

ROOT = 'https://github.com/PrismML-Eng/llama.cpp'


def checked_file(path, expected):
    with path.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != expected:
            raise ValueError(f'Checksum mismatch for {path.name}')


def prepare(job, output):
    profile = job['profile']
    pin = profile['baseline']
    release = job['release']
    tag = release['label']
    revision = release['revision']
    same_release = revision == pin['revision']
    if not SHA.fullmatch(revision) or (not same_release and
                                      not re.fullmatch(r'prism-b\d+-[a-f0-9]{7}', tag)):
        raise ValueError('Expected a pinned Prism release tag')
    if not same_release and not revision.startswith(tag.rsplit('-', 1)[-1]):
        raise ValueError('Prism tag and commit disagree')
    model = Path(profile['fixture']).resolve(strict=True)
    checked_file(model, pin['model_sha256'])
    baseline_archive = Path(pin['archive']).resolve(strict=True)
    checked_file(baseline_archive, pin['archive_sha256'])
    if same_release:
        runtime = unpack_runtime(baseline_archive, output / 'baseline-runtime')
        write(output / 'runtime-paths.json', dict.fromkeys(('baseline', 'candidate'), runtime))
        write(output / 'models.json', dict.fromkeys(('baseline', 'candidate'), str(model)))
        write(output / 'prism-provenance.json',
              {'archive': str(baseline_archive), 'sha256': pin['archive_sha256']})
        return
    filename = f'llama-{tag}-bin-ubuntu-rocm-7.2-x64.tar.gz'
    with urlopen(f'{ROOT}/releases/expanded_assets/{tag}', timeout=20) as response:
        html = response.read(2**20).decode()
    checksum = re.search(r'aria-label="Copy to clipboard digest for ' + re.escape(filename) +
                         r'"[^>]*value="sha256:([a-f0-9]{64})"', html)
    if not checksum:
        raise ValueError('Published ROCm binary digest unavailable')
    candidate_archive = output / filename
    url = f'{ROOT}/releases/download/{tag}/{filename}'
    subprocess.run(['curl', '--fail', '--silent', '--show-error', '--location',
                    '--max-time', '240', '--max-filesize', '500000000',
                    '--output', str(candidate_archive), url], check=True)
    checked_file(candidate_archive, checksum[1])
    runtimes = {'baseline': unpack_runtime(baseline_archive, output / 'baseline-runtime'),
                'candidate': unpack_runtime(candidate_archive, output / 'candidate-runtime')}
    write(output / 'runtime-paths.json', runtimes)
    write(output / 'models.json', dict.fromkeys(runtimes, str(model)))
    write(output / 'prism-provenance.json', {'release_asset': url, 'sha256': checksum[1]})


def unpack_runtime(archive, target):
    target.mkdir()
    with tarfile.open(archive) as bundle:
        bundle.extractall(target, filter='data')
    servers = list(target.rglob('llama-server'))
    if len(servers) != 1 or not servers[0].is_file():
        raise ValueError(f'Expected one server in {archive.name}')
    return str(servers[0].parent.resolve())


if __name__ == '__main__':
    job_file, output = map(Path, sys.argv[1:])
    prepare(json.loads(job_file.read_text()), output)
