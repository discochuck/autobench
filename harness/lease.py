"""Lease abstraction decoupling Autobench standalone execution from optional Labflow."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from typing import Any, Callable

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
    if gpu and str(gpu) != 'default':
        cmd += ['--gpu', str(gpu)]
    try:
        proc = run(cmd, timeout=5.0)
        if proc.returncode != 0:
            return False
        data = json.loads(proc.stdout)
        return bool(data.get('recovery_pending', False))
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def detect_daily_driver(
    *,
    router_container: str | None = None,
    runner: Runner | None = None,
    port_probe: Callable[[int], bool] | None = None,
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
            return {
                'detected': True,
                'kind': 'port',
                'identity': f'127.0.0.1:{port} ({label})',
                'port': port,
            }
    return {'detected': False, 'kind': 'none', 'identity': None}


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
        safe = ''.join(c if c.isalnum() or c in ('-', '_', ',') else '_' for c in self.gpu)
        lock_path = self.state / f'local-gpu-{safe}.lock'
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
            proc = self._runner(['docker', 'stop', '-t', '120', container], timeout=140.0)
            if proc.returncode != 0:
                self.recovery_path.unlink(missing_ok=True)
                self._release_lock()
                raise RuntimeError(f'Failed to pause daily-driver container {container}: {proc.stderr}')
            self._paused_container = container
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
        restore_err: str | None = None
        if self._paused_container:
            try:
                proc = self._runner(['docker', 'start', self._paused_container], timeout=60.0)
                if proc.returncode != 0:
                    restore_err = f'docker start {self._paused_container} failed: {proc.stderr}'
                else:
                    self.recovery_path.unlink(missing_ok=True)
                    self.daily_driver['action'] = 'paused_and_restored'
            except Exception as err:
                restore_err = str(err)
        self._release_lock()
        if restore_err and exc is None:
            raise RuntimeError(f'Failed to restore paused server: {restore_err}')


def recover_local(state: str | Path, *, runner: Runner | None = None) -> dict[str, Any]:
    """Recover a daily-driver server left paused by standalone Autobench."""
    run = runner or _default_runner
    marker_path = Path(state) / 'autobench-recovery.json'
    if not marker_path.is_file():
        return {'recovered': False, 'message': 'No pending local recovery marker.'}
    marker = json.loads(marker_path.read_text())
    start_cmd = marker.get('start_cmd') or ['docker', 'start', marker['container']]
    proc = run(start_cmd, timeout=60.0)
    if proc.returncode != 0:
        raise RuntimeError(f'Local recovery failed ({start_cmd}): {proc.stderr}')
    marker_path.unlink(missing_ok=True)
    return {'recovered': True, 'container': marker.get('container'), 'message': f'Restored {marker.get("container")}'}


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
    if gpu != 'default':
        cmd += ['--gpu', gpu]
    if timeout_s:
        cmd += ['--timeout', str(timeout_s)]
    if need_vram_mib is not None:
        cmd += ['--need-vram-mib', str(int(need_vram_mib))]
    if freeze_contract is not None:
        cmd += ['--freeze-contract', str(freeze_contract)]
    cmd += ['--', *adapter_argv]
    return cmd, lease_json
