"""Stage matched pinned llama.cpp baseline and candidate builds from one recipe."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from autobench import SHA, digest, write


def image_info(image: str) -> dict[str, Any]:
    return json.loads(subprocess.check_output(['docker', 'image', 'inspect', image]))[0]


def image_digest(info: dict[str, Any]) -> str | None:
    digests = info.get('RepoDigests') or []
    return digests[0] if digests else None


def pinned_image(image: str, revision: str) -> str:
    if not re.fullmatch(r'sha256:[a-f0-9]{64}', image):
        raise ValueError('Expected a Docker image ID')
    info = image_info(image)
    if info['Config']['Labels'].get('org.opencontainers.image.revision') != revision:
        raise ValueError(f'Image {image} lacks the expected source revision {revision}')
    return info['Id']


def build_cmake_flags(profile: dict[str, Any], repo: str = '') -> tuple[list[str], str]:
    """Compute backend-appropriate CMake flags from profile config (no hardcoded GPU target)."""
    backend = str(profile.get('backend', 'rocm')).strip().lower()
    targets = str(profile.get('gpu_targets') or '').strip()
    flags = [
        '-DCMAKE_BUILD_TYPE=Release',
        '-DGGML_NATIVE=OFF',
        '-DLLAMA_BUILD_TESTS=OFF',
        '-DLLAMA_BUILD_EXAMPLES=ON' if repo == 'ikawrakow/ik_llama.cpp' else '-DLLAMA_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_TOOLS=ON',
        '-DLLAMA_USE_PREBUILT_UI=OFF',
        '-DLLAMA_BUILD_UI=OFF',
        '-DLLAMA_CURL=OFF',
        '-DLLAMA_OPENSSL=OFF',
        '-DCMAKE_BUILD_RPATH=/app',
        '-DCMAKE_INSTALL_RPATH=/app',
    ]
    if backend == 'rocm':
        flags.append('-DGGML_HIP=ON')
        if repo == 'ikawrakow/ik_llama.cpp':
            flags.append('-DGGML_HIPBLAS=ON')
            if targets:
                flags.append(f'-DAMDGPU_TARGETS={targets}')
        if targets:
            flags.append(f'-DCMAKE_HIP_ARCHITECTURES={targets}')
    elif backend == 'cuda':
        flags.append('-DGGML_CUDA=ON')
        if targets:
            flags.append(f'-DCMAKE_CUDA_ARCHITECTURES={targets}')
    elif backend == 'vulkan':
        flags.append('-DGGML_VULKAN=ON')
    extra = [str(f) for f in (profile.get('cmake_flags') or [])]
    flags.extend(extra)
    return flags, targets or 'default'


def build_recipe_spec(profile: dict[str, Any], repo: str = '') -> dict[str, Any]:
    flags, targets = build_cmake_flags(profile, repo)
    spec = {
        'backend': str(profile.get('backend', 'rocm')).strip().lower(),
        'builder_image': profile.get('builder_image', ''),
        'base_image': (profile.get('baseline') or {}).get('image', ''),
        'cmake_flags': flags,
        'gpu_targets': targets,
    }
    spec['recipe_sha256'] = digest(spec)
    return spec


def _cache_path(output: Path) -> Path:
    if env_cache := os.environ.get('AUTOBENCH_BUILD_CACHE'):
        return Path(env_cache)
    return output.parents[2] / 'build-cache.json'


def _load_build_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _lookup_cached_build(cache_file: Path, revision: str, recipe_sha256: str) -> dict[str, Any] | None:
    cache = _load_build_cache(cache_file)
    entry = cache.get(f'{revision}:{recipe_sha256}')
    if not isinstance(entry, dict) or not entry.get('image_id'):
        return None
    try:
        info = image_info(entry['image_id'])
    except (OSError, subprocess.SubprocessError):
        return None
    labels = (info.get('Config') or {}).get('Labels') or {}
    if (
        info.get('Id') == entry['image_id']
        and labels.get('org.opencontainers.image.revision') == revision
        and labels.get('autobench.recipe_sha256') == recipe_sha256
    ):
        return entry
    return None


def _store_cached_build(cache_file: Path, revision: str, recipe_sha256: str, entry: dict[str, Any]) -> None:
    cache = _load_build_cache(cache_file)
    cache[f'{revision}:{recipe_sha256}'] = entry
    try:
        write(cache_file, cache)
    except OSError:
        pass


def render_dockerfile(
    toolchain_ref: str,
    base_ref: str,
    cmake_flags: list[str],
    jobs: int,
    revision: str,
    recipe_sha256: str,
    *,
    temporary: bool = True,
) -> str:
    joined_flags = ' '.join(cmake_flags)
    temp_label = 'true' if temporary else 'false'
    return f'''FROM {toolchain_ref} AS builder
USER root
ADD source.tar /src/
RUN --mount=type=cache,id=autobench-llama-ccache,target=/ccache \\
    CCACHE_FLAGS="" && \\
    if command -v ccache >/dev/null 2>&1; then \\
      export CCACHE_DIR=/ccache; \\
      CCACHE_FLAGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"; \\
    fi && \\
    cmake -S /src -B /build -G Ninja $CCACHE_FLAGS {joined_flags} \\
    && cmake --build /build --target llama-server llama-perplexity -j {jobs} || \\
       cmake --build /build --target llama-server -j {jobs}
RUN find /build -name '*.so*' ! -path '/build/bin/*' -exec cp -Pn -t /build/bin/ {{}} +
RUN cp /build/CMakeCache.txt /build/bin/CMakeCache.txt && \\
    sha256sum /build/bin/llama-server | awk '{{print $1}}' > /build/bin/.llama-server.sha256 && \\
    sha256sum /build/bin/CMakeCache.txt | awk '{{print $1}}' > /build/bin/.cmake-cache.sha256
FROM {base_ref}
RUN rm -f /app/libggml* /app/libllama* /app/libmtmd* /app/llama-server /app/llama-perplexity
COPY --from=builder /build/bin/ /app/
LABEL org.opencontainers.image.revision="{revision}"
LABEL autobench.recipe_sha256="{recipe_sha256}"
LABEL autobench.temporary="{temp_label}"
'''


def _extract_arm_provenance(image_id: str, revision: str, recipe: dict[str, Any]) -> dict[str, Any]:
    info = image_info(image_id)
    labels = (info.get('Config') or {}).get('Labels') or {}
    prov: dict[str, Any] = {
        'commit_sha': revision,
        'image_id': info['Id'],
        'image_digest': image_digest(info),
        'recipe_sha256': labels.get('autobench.recipe_sha256') or recipe.get('recipe_sha256'),
        'cmake_flags': recipe.get('cmake_flags', []),
        'gpu_targets': recipe.get('gpu_targets'),
        'toolchain_digest': recipe.get('toolchain_digest'),
        'binary_sha256': None,
        'cmake_cache_sha256': None,
        'runtime_version': None,
        'version': None,
        'system_info': None,
    }
    probe_script = (
        'python3 -c "'
        'import json, hashlib, pathlib, subprocess; '
        'out={}; '
        's=pathlib.Path(\"/app/llama-server\"); '
        'c=pathlib.Path(\"/app/CMakeCache.txt\"); '
        'out[\"binary_sha256\"]=hashlib.sha256(s.read_bytes()).hexdigest() if s.is_file() else None; '
        'out[\"cmake_cache_sha256\"]=hashlib.sha256(c.read_bytes()).hexdigest() if c.is_file() else None; '
        'r=pathlib.Path(\"/opt/rocm/.info/version\"); '
        'out[\"runtime_version\"]=\"rocm-\"+r.read_text().strip() if r.is_file() else None; '
        'p=subprocess.run([\"/app/llama-server\",\"--version\"],capture_output=True,text=True); '
        'out[\"version\"]=(p.stdout+p.stderr).strip()[:400] if p.returncode==0 else None; '
        'print(json.dumps(out))"'
    )
    try:
        out = subprocess.check_output(
            ['docker', 'run', '--rm', '--network', 'none', '--entrypoint', '/bin/sh', image_id, '-c', probe_script],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        prov.update(json.loads(out))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return prov


def build_image(
    revision: str,
    profile: dict[str, Any],
    output: Path,
    repo: str,
    *,
    role: str = 'candidate',
    temporary: bool = True,
) -> tuple[str, dict[str, Any]]:
    recipe = build_recipe_spec(profile, repo)
    recipe_sha = recipe['recipe_sha256']
    cache_file = _cache_path(output)
    if not temporary:
        if cached := _lookup_cached_build(cache_file, revision, recipe_sha):
            return cached['image_id'], cached

    context = output / f'llama-source-{role}'
    context.mkdir(exist_ok=True)
    source = context / 'source'
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run(
        ['git', '-C', str(source), '-c', 'credential.helper=', 'fetch', '--depth=1',
         f'https://github.com/{repo}.git', revision],
        check=True,
        timeout=300,
    )
    found = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'FETCH_HEAD'], text=True).strip()
    if found != revision:
        raise ValueError('Fetched llama.cpp commit differs from requested revision')
    with (context / 'source.tar').open('wb') as archive:
        subprocess.run(['git', '-C', str(source), 'archive', 'FETCH_HEAD'], stdout=archive, check=True)

    toolchain = profile['builder_image']
    base = profile['baseline']['image']
    temp_tags: list[str] = []

    def pin_local_tag(image_id: str, tag_role: str) -> tuple[str, str | None]:
        if not re.fullmatch(r'sha256:[a-f0-9]{64}', image_id):
            raise ValueError('All build images must be pinned by image ID')
        info = image_info(image_id)
        if info['Id'] != image_id:
            raise ValueError(f'Image ID mismatch for {tag_role}')
        tag = f'autobench-pin-{tag_role}:{image_id.split(":")[1][:12]}'
        subprocess.run(['docker', 'tag', image_id, tag], check=True)
        temp_tags.append(tag)
        return tag, image_digest(info)

    try:
        toolchain_ref, tc_digest = pin_local_tag(toolchain, 'builder')
        base_ref, _ = pin_local_tag(base, 'base')
        recipe['toolchain_digest'] = tc_digest or toolchain
        (context / '.dockerignore').write_text('*\n!Dockerfile\n!source.tar\n')
        jobs = int(profile.get('build_jobs') or max(2, min(8, (os.cpu_count() or 4) // 2)))
        (context / 'Dockerfile').write_text(
            render_dockerfile(
                toolchain_ref,
                base_ref,
                recipe['cmake_flags'],
                jobs,
                revision,
                recipe_sha,
                temporary=temporary,
            )
        )
        iid = output / f'{role}-image.txt'
        subprocess.run(
            ['docker', 'build', '--network=none', '--pull=false', '--iidfile', str(iid), str(context)],
            check=True,
            timeout=5400,
            env=dict(os.environ, DOCKER_BUILDKIT='1'),
        )
        img_id = pinned_image(iid.read_text().strip(), revision)
        prov = _extract_arm_provenance(img_id, revision, recipe)
        if not temporary:
            _store_cached_build(cache_file, revision, recipe_sha, prov)
        return img_id, prov
    finally:
        for tag in temp_tags:
            subprocess.run(['docker', 'rmi', tag], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def prepare(job: dict[str, Any], output: Path) -> None:
    profile = job['profile']
    baseline = profile['baseline']
    revision = job['release']['revision']
    if not SHA.fullmatch(revision):
        raise ValueError('Candidate llama.cpp revision must be pinned')
    model = Path(profile['fixture']).resolve(strict=True)
    with model.open('rb') as handle:
        if hashlib.file_digest(handle, 'sha256').hexdigest() != baseline['model_sha256']:
            raise ValueError('Engine benchmark GGUF checksum mismatch')
    repo = job['source'].removeprefix('github.com/')
    if repo not in {'ggml-org/llama.cpp', 'opensensenova/llama.cpp', 'ikawrakow/ik_llama.cpp'}:
        raise ValueError('Unknown llama.cpp build source')

    recipe = build_recipe_spec(profile, repo)
    provenance: dict[str, Any] = {'recipe': recipe, 'arms': {}}

    if runtime := baseline.get('runtime'):
        checkout = baseline['checkout']
        head = subprocess.check_output(['git', '-C', checkout, 'rev-parse', 'HEAD'], text=True).strip()
        if head != baseline['revision']:
            raise ValueError('Baseline checkout revision mismatch')
        with (Path(runtime) / 'llama-server').open('rb') as server:
            if hashlib.file_digest(server, 'sha256').hexdigest() != baseline['server_sha256']:
                raise ValueError('Baseline runtime checksum mismatch')
        write(output / 'runtime-paths.json', {'baseline': runtime})
        images = {'baseline': image_info(baseline['image'])['Id']}
        provenance['arms']['baseline'] = {
            'commit_sha': baseline['revision'],
            'image_id': images['baseline'],
            'binary_sha256': baseline['server_sha256'],
            'recipe_sha256': None,
        }
    elif revision == baseline['revision'] and baseline.get('image'):
        # Same-revision A/A calibration: reuse the already-pinned local image if its revision matches,
        # falling back to building baseline['revision'] when baseline['image'] is only a base runtime image.
        try:
            images = {'baseline': pinned_image(baseline['image'], baseline['revision'])}
            provenance['arms']['baseline'] = _extract_arm_provenance(images['baseline'], baseline['revision'], recipe)
        except ValueError:
            base_id, base_prov = build_image(
                baseline['revision'], profile, output, repo, role='baseline', temporary=False
            )
            images = {'baseline': base_id}
            provenance['arms']['baseline'] = base_prov
    elif profile.get('builder_image') and not profile.get('candidate_image'):
        # Matched build: compile baseline with the exact same recipe and cache it.
        base_id, base_prov = build_image(
            baseline['revision'], profile, output, repo, role='baseline', temporary=False
        )
        images = {'baseline': base_id}
        provenance['arms']['baseline'] = base_prov
    else:
        images = {'baseline': pinned_image(baseline['image'], baseline['revision'])}
        provenance['arms']['baseline'] = _extract_arm_provenance(images['baseline'], baseline['revision'], recipe)

    candidate_image = profile.get('candidate_image')
    if revision == baseline['revision']:
        images['candidate'] = images['baseline']
        provenance['arms']['candidate'] = dict(provenance['arms']['baseline'])
        if runtime:
            write(output / 'runtime-paths.json', dict.fromkeys(images, runtime))
    elif candidate_image:
        images['candidate'] = pinned_image(candidate_image, revision)
        provenance['arms']['candidate'] = _extract_arm_provenance(images['candidate'], revision, recipe)
    else:
        cand_id, cand_prov = build_image(revision, profile, output, repo, role='candidate', temporary=True)
        images['candidate'] = cand_id
        provenance['arms']['candidate'] = cand_prov

    b_rec = provenance['arms']['baseline'].get('recipe_sha256')
    c_rec = provenance['arms']['candidate'].get('recipe_sha256')
    provenance['recipe_matched'] = bool(b_rec and c_rec and b_rec == c_rec) or (revision == baseline['revision'])

    write(output / 'models.json', {key: str(model) for key in images})
    write(output / 'images.json', images)
    write(output / 'build-provenance.json', provenance)


if __name__ == '__main__':
    job_path, run_path = map(Path, sys.argv[1:])
    prepare(json.loads(job_path.read_text()), run_path)
