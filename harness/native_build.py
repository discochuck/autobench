"""Build both llama-server arms from immutable Git revisions, or identify supplied builds."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def _build_env():
    return {key: value for key, value in os.environ.items()
            if key not in ('HF_TOKEN', 'GH_TOKEN', 'GITHUB_TOKEN')}


def file_sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identify(binary, revision):
    path = Path(binary).expanduser().resolve(strict=True)
    proc = subprocess.run([str(path), '--version'], check=True, capture_output=True, env=_build_env(),
                          text=True, timeout=30)
    version = (proc.stdout + proc.stderr).strip()
    match = re.search(r'\b(?:version|build)\s*:?\s*v?[\d.]+\s*\(([0-9a-f]{7,40})\)', version, re.I)
    if not match:
        raise ValueError(f'{path}: --version did not identify a Git commit')
    commit = match.group(1).lower()
    if not revision.lower().startswith(commit):
        raise ValueError(f'{path}: reported {commit}, expected {revision}')
    return dict(path=str(path), commit_sha=revision, binary_sha256=file_sha(path),
                version=version[:500], reported_commit=commit)


def prepare_native(out, repo, refs, binaries, backend):
    supplied = all(binaries)
    if any(binaries) and not supplied:
        raise ValueError('Supply both --baseline-bin and --candidate-bin or neither')
    if not supplied and not shutil.which('cmake'):
        raise RuntimeError('Building llama-server requires CMake on PATH or two prebuilt binaries')
    flags = ['-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=OFF', '-DGGML_NATIVE=OFF',
             '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_TOOLS=ON',
             '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF',
             '-DLLAMA_CURL=OFF', '-DLLAMA_OPENSSL=OFF']
    for name, option in [('rocm', 'HIP'), ('cuda', 'CUDA'), ('vulkan', 'VULKAN'), ('metal', 'METAL')]:
        flags.append(f'-DGGML_{option}={"ON" if backend == name else "OFF"}')
    arms = {}
    resolved = {}
    with (out / 'build.log').open('w') as log:
        def run(*cmd):
            subprocess.run(cmd, stdout=log, env=_build_env(), stderr=subprocess.STDOUT, check=True, timeout=3600)

        for role, ref, binary in zip(('baseline', 'candidate'), refs, binaries):
            if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_./-]*', ref):
                raise ValueError(f'Invalid Git ref {ref!r}')
            src, build = out / role / 'source', out / role / 'build'
            if supplied and re.fullmatch('[a-fA-F0-9]{40}', ref):
                revision = ref.lower()
            elif ref in resolved:
                revision = resolved[ref]
            else:
                remote = str(Path(repo).resolve()) if Path(repo).is_dir() else 'https://' + repo.removeprefix('https://')
                run('git', 'init', '-q', str(src))
                run('git', '-C', str(src), 'fetch', '--depth=1', '--no-tags', '--', remote, ref)
                revision = subprocess.check_output(['git', '-C', str(src), 'rev-parse',
                                                     'FETCH_HEAD^{commit}'], text=True).strip()
                resolved[ref] = revision
            if not supplied:
                if role == 'candidate' and revision == arms['baseline']['commit_sha']:
                    arms[role] = dict(arms['baseline'])
                    continue
                run('git', '-C', str(src), 'checkout', '--detach', revision)
                run('cmake', '-S', str(src), '-B', str(build), *flags)
                run('cmake', '--build', str(build), '--config', 'Release', '--target', 'llama-server',
                    '--parallel', str(min(os.cpu_count() or 1, 8)))
                exe = 'llama-server.exe' if os.name == 'nt' else 'llama-server'
                binary, = (build / 'bin').rglob(exe)
            arm = identify(binary, revision)
            if not supplied:
                arm.update(cmake_flags=flags, cmake_cache_sha256=file_sha(build / 'CMakeCache.txt'))
            arms[role] = arm
    a, b = arms.values()
    same_commit = a['commit_sha'] == b['commit_sha']
    if same_commit != (a['binary_sha256'] == b['binary_sha256']):
        raise ValueError('A/B requires distinct binary hashes and A/A requires identical binaries')
    (out / 'build-provenance.json').write_text(json.dumps(
        dict(arms=arms, recipe_matched=True if not supplied else None), indent=2))
    return a, b
