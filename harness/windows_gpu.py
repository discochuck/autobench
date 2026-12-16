"""Read Windows dedicated memory without inferring adapter identity from enumeration order."""
import json
from pathlib import Path
import subprocess
import sys


def windows_exe(name):
    path = Path('/mnt/c/Windows/System32') / ('WindowsPowerShell/v1.0' if name == 'powershell.exe' else '') / name
    return str(path) if sys.platform == 'linux' and path.is_file() else name


def windows_gpu(index=0):
    # Win32_VideoController.AdapterRAM is a DWORD. Join 64-bit sizes to live
    # WDDM samples by LUID, excluding stale registry and software adapters.
    script = r"""
    $usage = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory
    $cards = foreach ($d in Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\DirectX\*') {
        if ($d.DedicatedVideoMemory -gt 0) {
            $key = 'luid_0x{0:x8}_0x{1:x8}_phys_0' -f ($d.AdapterLuid -shr 32), ($d.AdapterLuid -band 0xffffffffL)
            foreach ($u in $usage) {
                if ($u.Name -eq $key) {
                    [pscustomobject]@{name=$d.Description; total=$d.DedicatedVideoMemory; used=$u.DedicatedUsage; id=$key}
                }
            }
        }
    }
    ConvertTo-Json -InputObject @($cards | Sort-Object total -Descending) -Compress
    """
    try:
        raw = subprocess.check_output([windows_exe('powershell.exe'), '-NoProfile', '-NonInteractive',
                                       '-Command', script], text=True, stderr=subprocess.DEVNULL, timeout=10)
        card = json.loads(raw)[index]
        total, used = card['total'] / 1048576, card['used'] / 1048576
        if total > 0 and 0 <= used <= total:
            return dict(total_mib=total, used_mib=used, free_mib=total-used,
                        name=card['name'], luid=card['id'])
    except (OSError, subprocess.SubprocessError, TypeError, ValueError, KeyError, IndexError):
        pass
    return None
