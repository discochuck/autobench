"""Persistent HIP memory sensor; no allocations, one global sample per second."""
import ctypes
import json
import os
from pathlib import Path
import signal
import sys
import time

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))

# Docker keeps stdout open if its client dies. Only a live reader can renew
# this alarm over stdin, including when the Docker daemon never delivers EOF.
heartbeat = '--heartbeat' in sys.argv
if heartbeat:
    os.set_blocking(0, False)
    signal.alarm(30)

hip = ctypes.CDLL('/opt/rocm/lib/libamdhip64.so')
if hip.hipInit(0):
    raise RuntimeError('hipInit failed')
try:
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
        if heartbeat:
            try:
                ack = os.read(0, 4096)
            except BlockingIOError:
                continue
            if not ack:
                break
            signal.alarm(30)
except BrokenPipeError:
    sys.exit(0)
