"""Cross-platform OS primitives (Linux, WSL, macOS, Windows) using Python stdlib only."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

if sys.platform == 'win32':
    import msvcrt
else:
    import fcntl


def acquire_file_lock(fh: Any, *, blocking: bool = False) -> None:
    """Acquire an exclusive advisory lock on an open file handle; raises BlockingIOError if contended."""
    if sys.platform == 'win32':
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write('0')
            fh.flush()
        fh.seek(0)
        mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
        try:
            msvcrt.locking(fh.fileno(), mode, 1)
        except OSError as exc:
            raise BlockingIOError(str(exc)) from exc
    else:
        flags = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh, flags)


def release_file_lock(fh: Any) -> None:
    """Release an exclusive lock on an open file handle."""
    if sys.platform == 'win32':
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        fcntl.flock(fh, fcntl.LOCK_UN)


def popen_isolated_kwargs() -> dict[str, Any]:
    """Return subprocess.Popen kwargs to isolate a child in its own process group across OSes."""
    if sys.platform == 'win32':
        return {'creationflags': getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x00000200)}
    return {'start_new_session': True}


def terminate_process_tree(proc: subprocess.Popen[Any], *, grace: float = 30.0) -> None:
    """Gracefully terminate a spawned process tree (TERM -> grace -> KILL) on POSIX and Windows."""
    if proc.poll() is not None:
        return
    if sys.platform == 'win32':
        try:
            proc.terminate()
        except OSError:
            pass
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            pass
        subprocess.run(
            ['taskkill', '/PID', str(proc.pid), '/T', '/F'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=15,
        )
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return

    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=grace)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def default_user_dirs(app_name: str) -> tuple[Path, Path]:
    """Return (config_dir, state_dir) following Windows AppData or POSIX XDG conventions."""
    if sys.platform == 'win32':
        roaming = Path(os.environ.get('APPDATA', str(Path.home() / 'AppData/Roaming')))
        local = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData/Local')))
        return roaming / app_name, local / app_name
    cfg_root = Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home() / '.config'))).expanduser()
    state_root = Path(os.environ.get('XDG_STATE_HOME', str(Path.home() / '.local/state'))).expanduser()
    return cfg_root / app_name, state_root / app_name
