# WSL Popen.pid identifies a Linux interop process. Contain the Windows
# launcher before starting Ollama so even its earliest children are owned.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

public static class OllamaJob {
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern IntPtr CreateJobObject(IntPtr attributes, string name);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool SetInformationJobObject(IntPtr job, int kind, byte[] info, int size);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool QueryInformationJobObject(IntPtr job, int kind, byte[] info, int size, out int returned);
    [DllImport("iphlpapi.dll")]
    static extern uint GetExtendedTcpTable(byte[] table, ref int size, bool order, int family, int tableClass, uint reserved);

    static HashSet<int> JobPids(IntPtr job, int serverPid) {
        var pids = new HashSet<int> { serverPid };
        var buf = new byte[8 + 8 * 256];
        int returned;
        if (QueryInformationJobObject(job, 3, buf, buf.Length, out returned)) {
            int count = BitConverter.ToInt32(buf, 4);
            for (int i = 0; i < count && 8 + (i + 1) * 8 <= buf.Length; i++) {
                pids.Add((int)BitConverter.ToInt64(buf, 8 + i * 8));
            }
        }
        return pids;
    }

    static bool JobOwnsListener(IntPtr job, int serverPid, int port) {
        int size = 0;
        uint status = GetExtendedTcpTable(null, ref size, false, 2, 3, 0);
        if (status != 122 || size <= 0) return false; // ERROR_INSUFFICIENT_BUFFER
        var buf = new byte[size];
        if (GetExtendedTcpTable(buf, ref size, false, 2, 3, 0) != 0) return false;
        int entries = BitConverter.ToInt32(buf, 0);
        var pids = JobPids(job, serverPid);
        for (int i = 0; i < entries; i++) {
            int off = 4 + i * 24;
            if (off + 24 > buf.Length) break;
            int state = BitConverter.ToInt32(buf, off);
            uint addr = BitConverter.ToUInt32(buf, off + 4);
            int localPort = (buf[off + 8] << 8) | buf[off + 9];
            int ownerPid = BitConverter.ToInt32(buf, off + 20);
            if (state == 2 && (addr == 0x0100007Fu || addr == 0u) && localPort == port && pids.Contains(ownerPid)) {
                return true;
            }
        }
        return false;
    }

    public static int Serve(string executable, int port) {
        // JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Windows x64. The only
        // nonzero field is BasicLimitInformation.LimitFlags at offset 16.
        if (IntPtr.Size != 8) throw new PlatformNotSupportedException();
        var limits = new byte[144];
        BitConverter.GetBytes(0x2000).CopyTo(limits, 16); // KILL_ON_JOB_CLOSE
        var job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero ||
            !SetInformationJobObject(job, 9, limits, limits.Length) ||
            !AssignProcessToJobObject(job, Process.GetCurrentProcess().Handle))
            throw new Win32Exception(Marshal.GetLastWin32Error());

        // Keep the sole, non-inheritable job handle until this launcher exits.
        // EOF also handles a WSL parent dying without running its finally block.
        var parent = new Thread(() => { while (Console.ReadLine() != null) {} });
        parent.IsBackground = true;
        parent.Start();
        Console.WriteLine("AUTOBENCH_SERVER_START");
        Console.Out.Flush();
        var start = new ProcessStartInfo(executable, "serve") {
            UseShellExecute = false, RedirectStandardInput = true
        };
        using (var server = Process.Start(start)) {
            server.StandardInput.Close();
            var bindWatch = Stopwatch.StartNew();
            while (parent.IsAlive) {
                if (server.WaitForExit(50)) return server.ExitCode != 0 ? server.ExitCode : 1;
                if (JobOwnsListener(job, server.Id, port)) {
                    Console.WriteLine("AUTOBENCH_SERVER_PID=" + server.Id);
                    Console.Out.Flush();
                    break;
                }
                if (bindWatch.ElapsedMilliseconds > 30000) {
                    Console.Error.WriteLine("Timed out waiting for owned Ollama listener on port " + port);
                    return 1;
                }
            }
            while (parent.IsAlive) {
                if (server.WaitForExit(50)) return server.ExitCode;
            }
        }
        return 0;
    }
}
'@

# Refuse a port conflict before starting Ollama; Serve also verifies ownership after bind.
$port = [int]($env:OLLAMA_HOST.Split(':')[-1])
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port)
$listener.ExclusiveAddressUse = $true
try { $listener.Start() } finally { $listener.Stop() }
exit [OllamaJob]::Serve($env:AUTOBENCH_OLLAMA_EXE, $port)
