"""Platform detection and hardware/OS environment fingerprinting (stdlib only, injectable)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Callable

Runner = Callable[..., subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str], *, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _safe_run(cmd: list[str], runner: Runner, *, timeout: float = 10.0) -> tuple[str | None, str | None]:
    try:
        proc = runner(cmd, timeout=timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f'exit {proc.returncode}').strip().splitlines()
            return None, err[-1][:160] if err else f'exit {proc.returncode}'
        return (proc.stdout or '').strip(), None
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)


def detect_platform(
    *,
    uname: platform.uname_result | None = None,
    env: dict[str, str] | None = None,
    path_exists: Callable[[str], bool] | None = None,
    which: Callable[[str], str | None] | None = None,
) -> str:
    """Return one of: 'wsl', 'windows', 'darwin', 'linux-amd', 'linux-nvidia', 'linux', 'other'."""
    u = uname or platform.uname()
    e = env if env is not None else os.environ
    exists = path_exists or os.path.exists
    find_bin = which or shutil.which

    if u.system == 'Darwin':
        return 'darwin'
    if u.system == 'Windows':
        return 'windows'
    if u.system != 'Linux':
        return 'other'
    if e.get('WSL_DISTRO_NAME') or 'microsoft' in u.release.lower() or exists('/dev/dxg'):
        return 'wsl'
    if exists('/dev/kfd') or find_bin('rocm-smi'):
        return 'linux-amd'
    if exists('/dev/nvidiactl') or find_bin('nvidia-smi'):
        return 'linux-nvidia'
    return 'linux'


def _cpu_model_linux(proc_cpuinfo: str | None = None) -> str:
    text = proc_cpuinfo
    if text is None:
        try:
            text = Path('/proc/cpuinfo').read_text(errors='replace')
        except OSError as exc:
            return f'unavailable: {exc}'
    for line in text.splitlines():
        if line.lower().startswith('model name') and ':' in line:
            return line.split(':', 1)[1].strip()
    return platform.processor() or 'unavailable: model name not found'


def _ram_bytes_linux(proc_meminfo: str | None = None) -> int | str:
    text = proc_meminfo
    if text is None:
        try:
            text = Path('/proc/meminfo').read_text(errors='replace')
        except OSError as exc:
            return f'unavailable: {exc}'
    for line in text.splitlines():
        if line.startswith('MemTotal:'):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return 'unavailable: MemTotal not found'


def _parse_wsl_video_controllers(raw_json: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse PowerShell ConvertTo-Json output of Win32_VideoController."""
    data = json.loads(raw_json)
    items = data if isinstance(data, list) else [data]
    displays: list[dict[str, Any]] = []
    primary: dict[str, Any] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        w = item.get('CurrentHorizontalResolution')
        h = item.get('CurrentVerticalResolution')
        hz = item.get('CurrentRefreshRate')
        if w and h:
            displays.append({'resolution': f'{w}x{h}', 'refresh_hz': hz})
        # Prefer discrete adapter with highest AdapterRAM or first non-basic adapter
        name = str(item.get('Name') or '')
        if not primary or (
            'basic' in str(primary.get('Name', '')).lower()
            and 'basic' not in name.lower()
        ) or (int(item.get('AdapterRAM') or 0) > int(primary.get('AdapterRAM') or 0)):
            primary = item
    return primary, displays


def _parse_tdr_reg(output: str) -> tuple[int | str, int | str]:
    delay: int | str = 'default (2s, registry key unset)'
    level: int | str = 'default (3, registry key unset)'
    for line in output.splitlines():
        m_d = re.search(r'\bTdrDelay\s+REG_\w+\s+(0x[0-9a-fA-F]+|\d+)', line)
        if m_d:
            delay = int(m_d.group(1), 0)
        m_l = re.search(r'\bTdrLevel\s+REG_\w+\s+(0x[0-9a-fA-F]+|\d+)', line)
        if m_l:
            level = int(m_l.group(1), 0)
    return delay, level


def collect_environment(
    *,
    runner: Runner | None = None,
    platform_kind: str | None = None,
    uname: platform.uname_result | None = None,
    proc_cpuinfo: str | None = None,
    proc_meminfo: str | None = None,
) -> dict[str, Any]:
    """Collect the Part 5 `environment` block. Never raises; missing items become 'unavailable: <reason>'."""
    from harness.windows_gpu import windows_exe, windows_gpu
    run = runner or _default_runner
    u = uname or platform.uname()
    kind = platform_kind or detect_platform(uname=u)

    env_block: dict[str, Any] = {
        'platform_kind': kind,
        'os': u.system,
        'os_build': 'unavailable: not queried',
        'kernel': u.release,
        'wsl_version': 'unavailable: not wsl',
        'cpu': _cpu_model_linux(proc_cpuinfo) if u.system == 'Linux' else (u.processor or 'unavailable: unknown'),
        'ram_bytes': _ram_bytes_linux(proc_meminfo) if u.system == 'Linux' else 'unavailable: non-linux',
        'gpu': {
            'name': 'unavailable: not probed',
            'pci_id': 'unavailable: not probed',
            'vram_total': 'unavailable: not probed',
            'vbios': 'unavailable: not probed',
            'driver_version': 'unavailable: not probed',
            'runtime': 'unavailable: not probed',
            'is_display': kind in ('wsl', 'windows', 'darwin'),
            'power_limit': 'unavailable: not readable',
            'tuning_profile': 'unavailable: not readable',
        },
        'displays': [],
        'power_plan': 'unavailable: not queried',
        'tdr_delay_s': 'unavailable: non-windows',
        'tdr_level': 'unavailable: non-windows',
        'container_runtime': 'docker',
        'container_runtime_version': 'unavailable: docker not queried',
    }

    # Docker version (read-only client/server version string)
    dk_out, dk_err = _safe_run(['docker', 'version', '--format', '{{.Server.Version}}'], run, timeout=5.0)
    env_block['container_runtime_version'] = dk_out if dk_out else f'unavailable: {dk_err}'

    if kind in ('wsl', 'windows'):
        if kind == 'wsl':
            # WSL version
            wsl_out, wsl_err = _safe_run(['wsl.exe', '--version'], run, timeout=5.0)
            if wsl_out:
                cleaned = wsl_out.replace('\x00', '').strip()
                first = next((ln.strip() for ln in cleaned.splitlines() if 'wsl' in ln.lower()), cleaned.splitlines()[0])
                env_block['wsl_version'] = first
                win_line = next((ln.strip() for ln in cleaned.splitlines() if 'windows' in ln.lower()), None)
                if win_line:
                    env_block['os_build'] = win_line
            else:
                env_block['wsl_version'] = f'unavailable: {wsl_err}'
            powercfg_exe = '/mnt/c/Windows/System32/powercfg.exe'
        else:
            env_block['os_build'] = u.version or 'unavailable: unknown'
            env_block['wsl_version'] = 'n/a (native windows)'
            powercfg_exe = 'powercfg.exe'
            cpu_out, _ = _safe_run(
                ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                 '(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)'],
                run, timeout=10.0,
            )
            if cpu_out:
                env_block['cpu'] = cpu_out.splitlines()[0].strip()
            ram_out, _ = _safe_run(
                ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                 '(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory'],
                run, timeout=10.0,
            )
            if ram_out and ram_out.strip().isdigit():
                env_block['ram_bytes'] = int(ram_out.strip())

        # Power scheme
        pwr_out, pwr_err = _safe_run([powercfg_exe, '/getactivescheme'], run, timeout=10.0)
        env_block['power_plan'] = pwr_out if pwr_out else f'unavailable: {pwr_err}'

        # GPU + displays via Win32_VideoController
        ps_cmd = [
            windows_exe('powershell.exe') if runner is None else 'powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
            'Get-CimInstance Win32_VideoController | '
            'Select-Object Name,PNPDeviceID,DriverVersion,AdapterRAM,CurrentHorizontalResolution,CurrentVerticalResolution,CurrentRefreshRate | '
            'ConvertTo-Json -Compress',
        ]
        vc_out, vc_err = _safe_run(ps_cmd, run, timeout=15.0)
        if vc_out:
            try:
                primary, displays = _parse_wsl_video_controllers(vc_out)
                if runner is None and (card := windows_gpu()):
                    items = json.loads(vc_out)
                    primary = next((i for i in (items if isinstance(items, list) else [items])
                                    if i.get('Name') == card['name']), {'Name': card['name']})
                    primary['AdapterRAM'] = int(card['total_mib'] * 1048576)
                    env_block['gpu']['adapter_luid'] = card['luid']
                env_block['displays'] = displays
                if primary:
                    env_block['gpu']['name'] = primary.get('Name') or 'unavailable: empty'
                    env_block['gpu']['pci_id'] = primary.get('PNPDeviceID') or 'unavailable: empty'
                    env_block['gpu']['driver_version'] = primary.get('DriverVersion') or 'unavailable: empty'
                    if primary.get('AdapterRAM'):
                        env_block['gpu']['vram_total'] = int(primary['AdapterRAM'])
                    env_block['gpu']['is_display'] = bool(displays) or True
                    env_block['gpu']['tuning_profile'] = 'unknown (not readable from WMI)'
            except (ValueError, KeyError, TypeError) as exc:
                env_block['gpu']['name'] = f'unavailable: parse error ({exc})'
        else:
            env_block['gpu']['name'] = f'unavailable: {vc_err}'

        # TDR registry keys
        reg_out, reg_err = _safe_run(
            ['reg.exe', 'query', r'HKLM\System\CurrentControlSet\Control\GraphicsDrivers'],
            run,
            timeout=10.0,
        )
        if reg_out:
            delay, level = _parse_tdr_reg(reg_out)
            env_block['tdr_delay_s'] = delay
            env_block['tdr_level'] = level
        else:
            env_block['tdr_delay_s'] = f'unavailable: {reg_err}'
            env_block['tdr_level'] = f'unavailable: {reg_err}'

    elif kind == 'darwin':
        ver_out, _ = _safe_run(['sw_vers', '-productVersion'], run, timeout=5.0)
        bld_out, _ = _safe_run(['sw_vers', '-buildVersion'], run, timeout=5.0)
        env_block['os_build'] = f'macOS {ver_out} ({bld_out})' if ver_out else (u.version or 'unavailable: sw_vers')
        cpu_out, _ = _safe_run(['sysctl', '-n', 'machdep.cpu.brand_string'], run, timeout=5.0)
        if cpu_out:
            env_block['cpu'] = cpu_out.splitlines()[0].strip()
        mem_out, _ = _safe_run(['sysctl', '-n', 'hw.memsize'], run, timeout=5.0)
        if mem_out and mem_out.strip().isdigit():
            env_block['ram_bytes'] = int(mem_out.strip())
            env_block['gpu']['vram_total'] = int(mem_out.strip())
        pwr_out, pwr_err = _safe_run(['pmset', '-g', 'batt'], run, timeout=5.0)
        env_block['power_plan'] = pwr_out.splitlines()[0].strip() if pwr_out else f'unavailable: {pwr_err}'
        sp_out, sp_err = _safe_run(['system_profiler', 'SPDisplaysDataType', '-json'], run, timeout=15.0)
        if sp_out:
            try:
                sp_data = json.loads(sp_out).get('SPDisplaysDataType') or []
                if sp_data:
                    card = sp_data[0]
                    env_block['gpu']['name'] = card.get('sppci_model') or 'Apple GPU'
                    env_block['gpu']['runtime'] = card.get('spdisplays_mtlgfw') or 'metal'
                    env_block['gpu']['driver_version'] = env_block['os_build']
                    env_block['gpu']['is_display'] = True
                    displays = []
                    for d in card.get('spdisplays_ndrvs') or []:
                        res = d.get('_spdisplays_resolution') or d.get('spdisplays_resolution')
                        if res:
                            displays.append({'resolution': str(res), 'refresh_hz': None})
                    env_block['displays'] = displays
            except (ValueError, KeyError, TypeError) as exc:
                env_block['gpu']['name'] = f'unavailable: parse error ({exc})'
        else:
            env_block['gpu']['name'] = f'unavailable: {sp_err}'

    elif kind == 'linux-nvidia':
        nv_out, nv_err = _safe_run(
            [
                'nvidia-smi',
                '--query-gpu=name,pci.bus_id,memory.total,vbios_version,driver_version,power.limit',
                '--format=csv,noheader,nounits',
            ],
            run,
            timeout=10.0,
        )
        if nv_out:
            parts = [p.strip() for p in nv_out.splitlines()[0].split(',')]
            if len(parts) >= 6:
                env_block['gpu'].update(
                    name=parts[0],
                    pci_id=parts[1],
                    vram_total=int(float(parts[2])) * 1024 * 1024 if parts[2].replace('.', '', 1).isdigit() else parts[2],
                    vbios=parts[3],
                    driver_version=parts[4],
                    power_limit=parts[5],
                    runtime='cuda',
                )
        else:
            env_block['gpu']['name'] = f'unavailable: {nv_err}'
        env_block['os_build'] = u.version

    elif kind == 'linux-amd':
        rocm_out, rocm_err = _safe_run(['rocm-smi', '--showproductname', '--showvbios', '--showmeminfo', 'vram', '--json'], run, timeout=10.0)
        if rocm_out:
            try:
                parsed = json.loads(rocm_out)
                card = next(iter(parsed.values())) if isinstance(parsed, dict) and parsed else {}
                env_block['gpu'].update(
                    name=card.get('Card Series') or card.get('Card model') or 'unavailable: unknown',
                    vbios=card.get('VBIOS version') or 'unavailable: unknown',
                    vram_total=int(card['VRAM Total Memory (B)']) if str(card.get('VRAM Total Memory (B)', '')).isdigit() else 'unavailable: unknown',
                    runtime='rocm',
                )
            except (ValueError, StopIteration) as exc:
                env_block['gpu']['name'] = f'unavailable: parse error ({exc})'
        else:
            env_block['gpu']['name'] = f'unavailable: {rocm_err}'
        env_block['os_build'] = u.version
    else:
        env_block['os_build'] = u.version

    return env_block
