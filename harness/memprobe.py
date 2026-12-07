"""Persistent HIP memory sensor; no allocations, one global sample per second."""
import ctypes
import json
from pathlib import Path
import time

hip = ctypes.CDLL('/opt/rocm/lib/libamdhip64.so')
if hip.hipInit(0):
    raise RuntimeError('hipInit failed')
while True:
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    code = hip.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    if code:
        raise RuntimeError('hipMemGetInfo failed: ' + str(code))
    host = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                if line.startswith('MemAvailable:'))
    print(json.dumps({'time': time.time(), 'gpu_free': free.value, 'gpu_total': total.value,
                      'host_available': host}), flush=True)
    time.sleep(1)
