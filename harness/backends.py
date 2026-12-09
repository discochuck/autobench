"""Backend abstraction for ROCm, CUDA, Vulkan, and Metal benchmark runs."""

BACKENDS = {
    'rocm': {
        'docker_flags': ['--device=/dev/kfd', '--device=/dev/dri', '--group-add', 'video'],
        'mem_probe_cmd': ['rocm-smi', '--showmeminfo', 'vram', '--json'],
        'visible_env': 'ROCR_VISIBLE_DEVICES',
    },
    'cuda': {
        'docker_flags': ['--gpus', 'all'],
        'mem_probe_cmd': [
            'nvidia-smi', '--query-gpu=memory.used,memory.free,memory.total',
            '--format=csv,noheader,nounits',
        ],
        'visible_env': 'CUDA_VISIBLE_DEVICES',
    },
    'vulkan': {
        'docker_flags': ['--device=/dev/dri', '--group-add', 'video'],
        'mem_probe_cmd': [],
        'visible_env': 'VK_ICD_FILENAMES',
    },
    'metal': {
        'docker_flags': [],
        'mem_probe_cmd': [],
        'visible_env': '',
    },
}


def get_backend(name='rocm'):
    key = (name or 'rocm').strip().lower()
    if key not in BACKENDS:
        raise ValueError(f'Unsupported backend {name!r}; expected one of {", ".join(sorted(BACKENDS))}')
    return dict(BACKENDS[key], name=key)


def docker_device_flags(backend='rocm', gpu=None, *, platform_kind=None):
    spec = get_backend(backend)
    if platform_kind == 'wsl' and spec['name'] == 'rocm':
        flags = [
            '--device', '/dev/dxg',
            '-e', 'HSA_ENABLE_DXG_DETECTION=1',
            '-v', '/usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so:ro',
        ]
    else:
        flags = list(spec['docker_flags'])
    if gpu and str(gpu) != 'default':
        if spec['name'] == 'cuda':
            flags = ['--gpus', f'device={gpu}']
        elif spec['visible_env']:
            flags.extend(['-e', f"{spec['visible_env']}={gpu}"])
    return flags
