"""Stage a pinned llama.cpp ROCm release and compare it with the installed image."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from autobench import SHA, write


def image_info(image):
    return json.loads(subprocess.check_output(['docker', 'image', 'inspect', image]))[0]


def pinned_image(image, revision):
    if not re.fullmatch(r'sha256:[a-f0-9]{64}', image):
        raise ValueError('Expected a Docker image ID')
    info = image_info(image)
    if info['Config']['Labels']['org.opencontainers.image.revision'] != revision:
        raise ValueError(f'Image {image} lacks the expected source revision {revision}')
    return info['Id']


def build_image(revision, profile, output, repo):
    context = output / 'llama-source'
    context.mkdir()
    source = context / 'source'
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run(['git', '-C', str(source), '-c', 'credential.helper=', 'fetch', '--depth=1',
                    f'https://github.com/{repo}.git', revision], check=True, timeout=300)
    found = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'FETCH_HEAD'],
                                    text=True).strip()
    if found != revision:
        raise ValueError('Fetched llama.cpp commit differs from requested revision')
    with (context / 'source.tar').open('wb') as archive:
        subprocess.run(['git', '-C', str(source), 'archive', 'FETCH_HEAD'], stdout=archive, check=True)
    toolchain = profile['builder_image']
    base = profile['baseline']['image']
    temp_tags = []
    def pin_local_tag(image_id, role):
        if not re.fullmatch(r'sha256:[a-f0-9]{64}', image_id):
            raise ValueError('All build images must be pinned by image ID')
        info = image_info(image_id)
        if info['Id'] != image_id:
            raise ValueError(f'Image ID mismatch for {role}')
        tag = f'autobench-pin-{role}:{image_id.split(":")[1][:12]}'
        subprocess.run(['docker', 'tag', image_id, tag], check=True)
        temp_tags.append(tag)
        return tag

    try:
        toolchain_ref = pin_local_tag(toolchain, 'builder')
        base_ref = pin_local_tag(base, 'base')
        (context / '.dockerignore').write_text('*\n!Dockerfile\n!source.tar\n')
        jobs = int(profile.get('build_jobs') or max(2, min(8, (os.cpu_count() or 4) // 2)))
        examples_flag = 'ON' if repo == 'ikawrakow/ik_llama.cpp' else 'OFF'
        hip_extra = '-DGGML_HIPBLAS=ON -DAMDGPU_TARGETS=gfx1201' if repo == 'ikawrakow/ik_llama.cpp' else ''
        (context / 'Dockerfile').write_text(f'''FROM {toolchain_ref} AS builder
USER root
ADD source.tar /src/
RUN --mount=type=cache,id=autobench-llama-ccache,target=/ccache \\
    CCACHE_FLAGS="" && \\
    if command -v ccache >/dev/null 2>&1; then \\
      export CCACHE_DIR=/ccache; \\
      CCACHE_FLAGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"; \\
    fi && \\
    cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release $CCACHE_FLAGS \\
      -DGGML_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 {hip_extra} -DGGML_NATIVE=OFF \\
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES={examples_flag} -DLLAMA_BUILD_TOOLS=ON \\
      -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \\
      -DCMAKE_BUILD_RPATH=/app -DCMAKE_INSTALL_RPATH=/app \\
    && cmake --build /build --target llama-server -j {jobs} \\
    && find /build -name '*.so*' -exec cp -Pn {{}} /build/bin/ \\;
FROM {base_ref}
RUN rm -f /app/libggml* /app/libllama* /app/libmtmd* /app/llama-server
COPY --from=builder /build/bin/ /app/
LABEL org.opencontainers.image.revision="{revision}"
LABEL autobench.temporary="true"
''')
        iid = output / 'candidate-image.txt'
        subprocess.run(['docker', 'build', '--network=none', '--pull=false', '--iidfile', str(iid),
                        str(context)], check=True, timeout=5400,
                       env=dict(os.environ, DOCKER_BUILDKIT='1'))
        return pinned_image(iid.read_text().strip(), revision)
    finally:
        for tag in temp_tags:
            subprocess.run(['docker', 'rmi', tag], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)


def prepare(job, output):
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
    if runtime := baseline.get('runtime'):
        checkout = baseline['checkout']
        head = subprocess.check_output(['git', '-C', checkout, 'rev-parse', 'HEAD'],
                                       text=True).strip()
        if head != baseline['revision']:
            raise ValueError('Baseline checkout revision mismatch')
        with (Path(runtime) / 'llama-server').open('rb') as server:
            if hashlib.file_digest(server, 'sha256').hexdigest() != baseline['server_sha256']:
                raise ValueError('Baseline runtime checksum mismatch')
        write(output / 'runtime-paths.json', {'baseline': runtime})
        images = {'baseline': image_info(baseline['image'])['Id']}
    else:
        images = {'baseline': pinned_image(baseline['image'], baseline['revision'])}
    candidate_image = profile.get('candidate_image')
    if revision == baseline['revision']:
        images['candidate'] = images['baseline']
        if runtime:
            write(output / 'runtime-paths.json', dict.fromkeys(images, runtime))
    else:
        images['candidate'] = (pinned_image(candidate_image, revision) if candidate_image else
                               build_image(revision, profile, output, repo))
    write(output / 'models.json', {key: str(model) for key in images})
    write(output / 'images.json', images)


if __name__ == '__main__':
    job_path, run_path = map(Path, sys.argv[1:])
    prepare(json.loads(job_path.read_text()), run_path)
