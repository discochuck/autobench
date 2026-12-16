# WSL Popen.pid identifies a Linux interop process. Contain the Windows
# launcher before starting Ollama so even its earliest children are owned.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -TypeDefinition @'
using System;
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

    public static int Serve(string executable) {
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
        var parent = new Thread(() => { Console.ReadLine(); });
        parent.IsBackground = true;
        parent.Start();
        var start = new ProcessStartInfo(executable, "serve") {
            UseShellExecute = false, RedirectStandardInput = true
        };
        using (var server = Process.Start(start)) {
            server.StandardInput.Close();
            Console.WriteLine("AUTOBENCH_SERVER_PID=" + server.Id);
            while (parent.IsAlive) {
                if (server.WaitForExit(200)) return server.ExitCode;
            }
        }
        return 0;
    }
}
'@

# Refuse a port conflict before the adapter can talk to an existing service.
$port = [int]($env:OLLAMA_HOST.Split(':')[-1])
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $port)
$listener.ExclusiveAddressUse = $true
try { $listener.Start() } finally { $listener.Stop() }
exit [OllamaJob]::Serve($env:AUTOBENCH_OLLAMA_EXE)
