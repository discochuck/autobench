"""Lease abstraction decoupling Autobench standalone execution from optional Labflow."""

from __future__ import annotations

from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from typing import Any, Callable
from urllib.request import Request, urlopen

from harness.contention import device_memory, compute_reserve_mib

from harness.compat import acquire_file_lock, release_file_lock

KNOWN_LLM_PORTS: tuple[tuple[int, str], ...] = (
    (8080, 'llama-server/router'),
    (11434, 'ollama'),
    (8000, 'vllm/sglang'),
    (1234, 'lm-studio/local-studio'),
)

Runner = Callable[..., subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str], *, timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _default_port_open(port: int) -> bool:
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=0.3):
            return True
    except OSError:
        return False


def detect_labflow(
    *,
    which: Callable[[str], str | None] | None = None,
    runner: Runner | None = None,
) -> tuple[bool, dict[str, Any] | str]:
    """Detect Labflow CLI and verify protocol >= 1 via `labflow version --json`."""
    find_bin = which or shutil.which
    if not find_bin('labflow'):
        return False, 'labflow binary not found on PATH'
    run = runner or _default_runner
    try:
        proc = run(['labflow', 'version', '--json'], timeout=5.0)
        if proc.returncode != 0:
            return False, f'labflow version --json exited {proc.returncode}'
        data = json.loads(proc.stdout)
        proto = int(data.get('protocol', 0))
        if proto < 1:
            return False, f'labflow protocol {proto} < 1'
        return True, {'version': data.get('version'), 'protocol': proto}
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        return False, f'labflow version probe failed: {exc}'


def query_labflow_recovery(
    gpu: str | None = None,
    *,
    which: Callable[[str], str | None] | None = None,
    runner: Runner | None = None,
) -> bool:
    """Query Labflow recovery status via `labflow status --json` (never reads Labflow state files directly)."""
    ok, _ = detect_labflow(which=which, runner=runner)
    if not ok:
        return False
    run = runner or _default_runner
    cmd = ['labflow', 'status', '--json']
    if gpu is not None:
        cmd += ['--gpu', str(gpu)]
    try:
        proc = run(cmd, timeout=5.0)
        if proc.returncode != 0:
            return False
        data = json.loads(proc.stdout)
        return bool(data.get('recovery_pending', False))
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def _idle_labflow_gateway() -> bool:
    """An idle gateway queues model loads behind the current Labflow job."""
    conn = http.client.HTTPConnection('127.0.0.1', 8080, timeout=1)
    try:
        conn.request('GET', '/health')
        response = conn.getresponse()
        if response.status != 200:
            return False
        data = json.loads(response.read(8192))
        return (isinstance(data, dict) and data.get('status') == 'ok'
                and data.get('router') is True and data.get('labflow_guarded') is True
                and data.get('backend_running') is False
                and data.get('active_model', True) is None
                and data.get('starting_model', True) is None
                and data.get('in_flight') == 0)
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        conn.close()


def detect_daily_driver(
    *,
    router_container: str | None = None,
    runner: Runner | None = None,
    port_probe: Callable[[int], bool] | None = None,
    labflow_admitted: bool = False,
) -> dict[str, Any]:
    """Detect whether a daily-driver local LLM server is currently active."""
    run = runner or _default_runner
    check_port = port_probe or _default_port_open

    if router_container:
        try:
            proc = run(['docker', 'inspect', '--format', '{{.State.Running}}', router_container], timeout=5.0)
            if proc.returncode == 0 and proc.stdout.strip() == 'true':
                return {
                    'detected': True,
                    'kind': 'docker',
                    'identity': router_container,
                }
        except (OSError, subprocess.SubprocessError):
            pass

    for port, label in KNOWN_LLM_PORTS:
        if check_port(port):
            if labflow_admitted and port == 8080 and _idle_labflow_gateway():
                continue
            return {
                'detected': True,
                'kind': 'port',
                'identity': f'127.0.0.1:{port} ({label})',
                'port': port,
            }
    return {'detected': False, 'kind': 'none', 'identity': None}


def _check_inference():
    base = os.environ.get('AUTOBENCH_ROUTER_URL', 'http://127.0.0.1:8080').rstrip('/')
    with urlopen(base + '/health', timeout=5) as response:
        if json.load(response).get('status') != 'ok':
            raise RuntimeError('Router health check failed')
    payload = {'prompt': 'hi', 'n_predict': 1, 'temperature': 0, 'cache_prompt': False}
    if model := os.environ.get('AUTOBENCH_ROUTER_MODEL'):
        payload['model'] = model
    req = Request(base + '/completion', data=json.dumps(payload).encode(),
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=30) as response:
        result = json.load(response)
    if result.get('error') or not (result.get('content') or result.get('tokens') or result.get('tokens_predicted') == 1):
        raise RuntimeError('Router canary failed')


def _restore(marker_path, run):
    container = json.loads(marker_path.read_text())['container']
    proc = run(['docker', 'start', container], timeout=60.0)
    if proc.returncode:
        raise RuntimeError(f'Local recovery failed for {container}: {proc.stderr}')
    deadline = time.monotonic() + 120
    while True:
        try:
            _check_inference()
            break
        except (OSError, ValueError, RuntimeError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Router did not recover: {exc}') from exc
            time.sleep(1)
    marker_path.unlink()
    return container


def check_capacity(need, gpu='default'):
    if need is None:
        return
    if need < 0:
        raise ValueError('Negative VRAM requirement')
    if gpu not in ('default', '0'):
        raise RuntimeError('Explicit standalone capacity checks currently require the primary GPU')
    free = device_memory().get('vram_free_mib')
    if free is None or free < need + compute_reserve_mib(is_display=True):
        raise RuntimeError(f'Cannot verify {need} MiB plus display reserve (free={free})')


class LocalLease:
    """Standalone GPU execution lease with flock, daily-driver detection, and optional safe pause/restore."""

    def __init__(
        self,
        state: str | Path,
        gpu: str = 'default',
        *,
        pause_server: bool = False,
        router_container: str | None = None,
        runner: Runner | None = None,
        port_probe: Callable[[int], bool] | None = None,
    ):
        self.state = Path(state)
        self.gpu = gpu or 'default'
        self.pause_server = pause_server
        self.router_container = router_container or os.environ.get('AUTOBENCH_ROUTER_CONTAINER') or None
        self._runner = runner or _default_runner
        self._port_probe = port_probe or _default_port_open
        self._lock_fh: Any = None
        self._paused_container: str | None = None
        self.daily_driver: dict[str, Any] = {'detected': False, 'identity': None, 'action': 'none'}
        self.recovery_path = self.state / 'autobench-recovery.json'

    def __enter__(self) -> LocalLease:
        self.state.mkdir(parents=True, exist_ok=True)
        # One shared router and recovery marker require a single local lock.
        lock_path = self.state / 'local-gpu-default.lock'
        self._lock_fh = lock_path.open('a+')
        try:
            acquire_file_lock(self._lock_fh, blocking=False)
        except BlockingIOError as exc:
            self._lock_fh.close()
            self._lock_fh = None
            raise RuntimeError(f'Local GPU {self.gpu!r} lease is already held by another Autobench process') from exc

        if self.recovery_path.exists():
            self._release_lock()
            raise RuntimeError(
                f'Pending local recovery marker {self.recovery_path}; run `autobench recover` first'
            )

        dd = detect_daily_driver(
            router_container=self.router_container,
            runner=self._runner,
            port_probe=self._port_probe,
        )
        if dd['detected']:
            if not self.pause_server:
                self._release_lock()
                raise RuntimeError(
                    f'Daily-driver inference server detected ({dd["identity"]}). '
                    'Refusing to run standalone without --pause-server (or use Labflow).'
                )
            if dd['kind'] != 'docker':
                self._release_lock()
                raise RuntimeError(
                    f'Non-Docker daily-driver server detected on {dd["identity"]}. '
                    'Stop it manually or configure Labflow hooks.'
                )
            container = str(dd['identity'])
            marker = {
                'created_at': datetime.now(timezone.utc).isoformat(),
                'gpu': self.gpu,
                'container': container,
                'start_cmd': ['docker', 'start', container],
            }
            tmp = self.recovery_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(marker, indent=2) + '\n')
            tmp.replace(self.recovery_path)
            self._paused_container = container
            try:
                proc = self._runner(['docker', 'stop', '-t', '120', container], timeout=140.0)
                stopped = self._runner(['docker', 'inspect', '--format', '{{.State.Running}}', container], timeout=10)
                if proc.returncode or stopped.returncode or stopped.stdout.strip() != 'false':
                    raise RuntimeError(f'Failed to pause daily-driver container {container}: {proc.stderr}')
            except BaseException:
                self.__exit__(None, None, None)
                raise
            self.daily_driver = {**dd, 'action': 'paused'}
        else:
            self.daily_driver = {**dd, 'action': 'none'}
        return self

    def _release_lock(self) -> None:
        if self._lock_fh is not None:
            try:
                release_file_lock(self._lock_fh)
            finally:
                self._lock_fh.close()
                self._lock_fh = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._paused_container:
                _restore(self.recovery_path, self._runner)
                self.daily_driver['action'] = 'paused_and_restored'
        finally:
            self._release_lock()


def recover_local(state: str | Path, *, runner: Runner | None = None) -> dict[str, Any]:
    marker = Path(state) / 'autobench-recovery.json'
    if not marker.is_file():
        return {'recovered': False, 'message': 'No pending local recovery marker.'}
    with (Path(state) / 'local-gpu-default.lock').open('a+') as lock:
        acquire_file_lock(lock, blocking=False)
        container = _restore(marker, runner or _default_runner)
    return {'recovered': True, 'container': container, 'message': f'Restored {container}'}


def build_labflow_command(
    *,
    run_dir: Path,
    gpu: str,
    adapter_argv: list[str],
    timeout_s: float | None = None,
    freeze_contract: Path | None = None,
    need_vram_mib: float | None = None,
) -> tuple[list[str], Path]:
    """Construct a Labflow v1 protocol command and lease JSON output path."""
    lease_json = run_dir / 'lease.json'
    cmd = ['labflow', 'run', '--project', str(run_dir), '--priority', '0', '--lease-json', str(lease_json)]
    if gpu is not None:
        cmd += ['--gpu', gpu]
    if timeout_s:
        cmd += ['--timeout', str(timeout_s)]
    if need_vram_mib is not None:
        cmd += ['--need-vram-mib', str(int(need_vram_mib))]
    if freeze_contract is not None:
        cmd += ['--freeze-contract', str(freeze_contract)]
    cmd += ['--', *adapter_argv]
    return cmd, lease_json
