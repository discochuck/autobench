#!/usr/bin/env bash
set -euo pipefail
revision=$1
out=$2
fixture=$3
[[ "$revision" =~ ^[0-9a-f]{40}$ ]]
mkdir -p "$out"
git init -q "$out/source"
GIT_TERMINAL_PROMPT=0 git -C "$out/source" -c credential.helper= fetch --depth=1 \
    https://github.com/mw00/project-maya.git "$revision"
git -C "$out/source" checkout --quiet --detach FETCH_HEAD
test "$(git -C "$out/source" rev-parse HEAD)" = "$revision"
dependency=$(git -C "$out/source" show HEAD:CMakeLists.txt |
    sed -n '/FetchContent_Declare(strata_llamacpp/,/)/s/.*GIT_TAG \([0-9a-f]*\).*/\1/p')
test "$dependency" = 3cf03257f219afbe7334045ff7c6a06ac68c627d
image=$(docker image inspect local/maya-hy4-build:roc72 --format '{{.Id}}')
docker run --pull never --rm --init --network none --memory 12g --cpus 4 \
    --user "$(id -u):$(id -g)" -v "$out:/work" \
    -v "$fixture/ggml-source:/ggml:ro" -w /work "$image" bash -ec '
    cmake -S source -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_PREFILL_MMQ=ON \
        -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSTRATA_GGML_DIR=/ggml
    cmake --build build --target maya-hy4 --parallel 4
'
