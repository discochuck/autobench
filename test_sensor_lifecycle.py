"""Exercise actual sensor pipes and cancellation without a model or GPU."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import uuid

from harness import rocm_gguf as harness

ROOT = Path(__file__).resolve().parent
with patch.object(sys, 'path', [str(ROOT / 'adapters'), *sys.path]):
    spec = importlib.util.spec_from_file_location('ollama_engine', ROOT / 'adapters/ollama-engine.py')
    ollama = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ollama)

# Run the real probe loop in a child with only the HIP driver replaced.
FAKE_HIP = """
import ctypes
class FakeHIP:
    def hipInit(self, device):
        return 0
    def hipMemGetInfo(self, free, total):
        free._obj.value = 6 * 2**30
        total._obj.value = 8 * 2**30
        return 0
ctypes.CDLL = lambda path: FakeHIP()
"""
SAMPLE = {'gpu_free': 6 * 2**30, 'gpu_total': 8 * 2**30}


class SensorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(harness, 'ROOT', self.root))

    def test_sensor_commands_forward_stdin_and_use_reservation(self):
        job = uuid.uuid4().hex
        with patch.dict(os.environ, LABFLOW_JOB=job):
            for native in (True, False):
                cmd = harness.rocm_sensor_command('test', 'image', self.root, native_linux=native)
                self.assertEqual(cmd[:2], ['docker', 'run'])
                self.assertNotIn('-d', cmd)
                for arg in ['--rm', '--init', '-i', '--heartbeat', 'labflow.job=' + job,
                            'autobench.labflow-job=' + job, '/dev/kfd' if native else '/dev/dxg']:
                    self.assertIn(arg, cmd)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux /proc and alarm required')
    def test_probe_exits_when_reader_closes_stdin(self):
        code = FAKE_HIP + (ROOT / 'harness/memprobe.py').read_text()
        proc = harness.spawn_sensor([sys.executable, '-u', '-c', code, '--heartbeat'], self.root)
        try:
            self.assertEqual(json.loads(proc.stdout.readline())['gpu_free'], SAMPLE['gpu_free'])
            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=4), 0)
        finally:
            harness.stop_sensor(proc, None)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux /proc and alarm required')
    def test_no_heartbeat_expires_even_if_stdin_remains_open(self):
        # Speed up the kernel alarm while keeping the actual signal disposition.
        code = FAKE_HIP + """
import signal
alarm = signal.alarm
signal.alarm = lambda seconds: alarm(2)
""" + (ROOT / 'harness/memprobe.py').read_text()
        proc = harness.spawn_sensor([sys.executable, '-u', '-c', code, '--heartbeat'], self.root)
        try:
            self.assertEqual(proc.wait(timeout=5), -signal.SIGALRM)
            self.assertFalse(proc.stdin.closed)
        finally:
            harness.stop_sensor(proc, None)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux /proc and alarm required')
    def test_watch_heartbeat_keeps_probe_alive_past_alarm(self):
        code = FAKE_HIP + """
import signal
alarm = signal.alarm
signal.alarm = lambda seconds: alarm(2)
""" + (ROOT / 'harness/memprobe.py').read_text()
        proc = harness.spawn_sensor([sys.executable, '-u', '-c', code, '--heartbeat'], self.root)
        watch = harness.Watch(proc)
        try:
            deadline = time.monotonic() + 5
            started = time.monotonic()
            while (len(watch.samples) < 3 or time.monotonic() - started < 2.6) and time.monotonic() < deadline:
                watch.check() if watch.last is not None else None
                time.sleep(.1)
            watch.check()
            self.assertIsNone(proc.poll())
            self.assertGreaterEqual(len(watch.samples), 3)
        finally:
            harness.stop_sensor(proc, watch)

    def test_stalled_request_before_headers_is_interrupted_by_watch(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(('127.0.0.1', 0))
        server.listen(2)
        port = server.getsockname()[1]
        accepted = []
        done = threading.Event()
        def accept_and_stall():
            server.settimeout(0.5)
            while not done.is_set():
                try:
                    conn, _ = server.accept()
                    accepted.append(conn)
                except OSError:
                    if done.is_set():
                        return
        t = threading.Thread(target=accept_and_stall, daemon=True)
        t.start()
        def cleanup():
            done.set()
            server.close()
            for conn in accepted:
                conn.close()
            t.join(timeout=2)
        self.addCleanup(cleanup)

        proc = harness.spawn_sensor(
            [sys.executable, '-u', '-c',
             f'import time; print({json.dumps(dict(SAMPLE, host_available=5*2**30))!r}); time.sleep(30)'],
            self.root,
        )
        watch = harness.Watch(proc)
        self.addCleanup(harness.stop_sensor, proc, watch)
        deadline = time.monotonic() + 3
        while watch.last is None and time.monotonic() < deadline:
            time.sleep(.01)
        watch.check()
        timer = threading.Timer(.15, watch.trip, args=('Memory probe stale for more than 10 seconds',))
        timer.start()
        self.addCleanup(timer.cancel)
        started = time.monotonic()
        with patch.object(harness, 'BASE', f'http://127.0.0.1:{port}'):
            with self.assertRaisesRegex(RuntimeError, 'probe stale'):
                harness.streaming([1, 2], 4, watch)
        self.assertLess(time.monotonic() - started, 3.0)

    def test_watch_acknowledges_real_samples_and_trips_on_low_memory(self):
        code = f"""import sys
print({json.dumps(dict(SAMPLE, host_available=5*2**30))!r})
assert sys.stdin.readline()
print({json.dumps(dict(SAMPLE, gpu_free=0, host_available=5*2**30))!r})
assert sys.stdin.readline()
"""
        proc = harness.spawn_sensor([sys.executable, '-u', '-c', code], self.root)
        watch = harness.Watch(proc)
        try:
            watch.reader.join(timeout=4)
            self.assertEqual(len(watch.samples), 2)
            with self.assertRaisesRegex(RuntimeError, 'GPU free memory'):
                watch.check()
        finally:
            harness.stop_sensor(proc, watch)

    @unittest.skipUnless(os.environ.get('AUTOBENCH_TEST_DOCKER_IMAGE'), 'opt-in local Docker image')
    def test_docker_sensor_dies_after_client_sigkill(self):
        job = uuid.uuid4().hex
        name = 'autobench-test-' + job
        code = FAKE_HIP + (ROOT / 'harness/memprobe.py').read_text()
        with patch.dict(os.environ, LABFLOW_JOB=job):
            cmd = harness.sensor_command(name, os.environ['AUTOBENCH_TEST_DOCKER_IMAGE'], code,
                                         ['--read-only', '--cap-drop', 'ALL', '--no-healthcheck'])
        cmd.insert(-2, '-c')
        proc = harness.spawn_sensor(cmd, self.root)
        watch = harness.Watch(proc)
        def exists():
            return name in subprocess.check_output(
                ['docker', 'ps', '-a', '--filter', 'label=labflow.job=' + job, '--format', '{{.Names}}'],
                text=True, timeout=5).splitlines()
        try:
            deadline = time.monotonic() + 10
            while len(watch.samples) < 2 and not watch.error and time.monotonic() < deadline:
                time.sleep(.1)
            watch.check()
            self.assertTrue(exists())
            proc.kill()
            proc.wait(timeout=5)
            deadline = time.monotonic() + 35
            while exists() and time.monotonic() < deadline:
                time.sleep(.5)
            self.assertFalse(exists())
        finally:
            harness.stop_sensor(proc, watch)
            if exists():
                subprocess.run(['docker', 'rm', '-f', name], timeout=10)


@unittest.skipUnless(os.environ.get('AUTOBENCH_TEST_OLLAMA_EXE'), 'opt-in WSL Ollama executable')
class WindowsServerTests(unittest.TestCase):
    def test_port_conflict_does_not_disturb_first_server(self):
        exe = Path(os.environ['AUTOBENCH_TEST_OLLAMA_EXE']).resolve(strict=True)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=exe.parent)))
        # Ask the Windows TCP stack for an available port. WSL can have a
        # different set of excluded and occupied port ranges.
        port = subprocess.check_output([
            ollama.POWERSHELL, '-NoProfile', '-NonInteractive', '-Command',
            "$ErrorActionPreference='Stop'; $l=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0);"
            "try { $l.Start(); $l.LocalEndpoint.Port } finally { $l.Stop() }",
        ], timeout=10)
        self.enterContext(patch.object(ollama, 'PORT', int(port)))
        env = ollama._windows_env(4096, ollama._win_path(root / 'models'))
        log = root / 'server.log'
        server = ollama._start_windows_server(exe, env, log)
        self.addCleanup(ollama._stop_windows_server, server)
        deadline = time.monotonic() + 15
        while server.poll() is None and time.monotonic() < deadline:
            if b'AUTOBENCH_SERVER_PID=' in log.read_bytes():
                break
            time.sleep(.1)
        self.assertIsNone(server.poll(), log.read_bytes()[:800])
        self.assertIn(b'AUTOBENCH_SERVER_START', log.read_bytes())
        self.assertIn(b'AUTOBENCH_SERVER_PID=', log.read_bytes())
        conflict = ollama._start_windows_server(exe, env, root / 'conflict.log')
        self.addCleanup(ollama._stop_windows_server, conflict)
        self.assertNotEqual(conflict.wait(timeout=10), 0)
        self.assertNotIn(b'AUTOBENCH_SERVER_PID=', (root / 'conflict.log').read_bytes())
        self.assertIsNone(server.poll())
        tags = [str(ollama.WIN_CURL), '-q', '-fsS', '--noproxy', '*', '--max-time', '4',
                f'http://127.0.0.1:{ollama.PORT}/api/tags']
        self.assertIn('models', json.loads(subprocess.check_output(tags, timeout=6)))
        ollama._stop_windows_server(server)
        self.assertNotEqual(subprocess.run(tags, capture_output=True, timeout=6).returncode, 0)


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ollama, 'ROUTER', ''))
        self.enterContext(patch.object(ollama, 'WIN_CACHE_ROOT', self.root))
        self.enterContext(patch.object(ollama, '_win_path', side_effect=str))
        for key in ('ROOT', 'MODEL_ROOT', 'AUX', 'CANDIDATE', 'CTX'):
            self.enterContext(patch.object(harness, key, getattr(harness, key)))
        harness.ROOT = self.root
        self.job = {'profile': {'prefill_lengths': [4096]}}
        (self.root / 'ollama-staging.json').write_text(json.dumps({
            'mode': 'windows-rocm', 'fixture': 'model.gguf',
            'baseline_exe': 'baseline.exe', 'candidate_exe': 'candidate.exe',
            'baseline_tag': 'a', 'candidate_tag': 'b',
        }))

    def child(self, code, **kwargs):
        proc = subprocess.Popen([sys.executable, '-u', '-c', code], text=True, **kwargs)
        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=4)
            for stream in (proc.stdin, proc.stdout):
                if stream:
                    stream.close()
        self.addCleanup(cleanup)
        return proc

    def probe(self):
        return self.child(f'import time; print({json.dumps(SAMPLE)!r}); time.sleep(30)', stdout=subprocess.PIPE)

    def test_probe_start_failure_cannot_kill_unrelated_servers(self):
        with patch.object(ollama, '_start_windows_memprobe', side_effect=OSError('no sensor')), \
             patch.object(subprocess, 'run') as run, patch.object(subprocess, 'Popen') as popen:
            with self.assertRaisesRegex(OSError, 'no sensor'):
                ollama.run(self.job, self.root)
            run.assert_not_called()
            popen.assert_not_called()

    def test_ollama_prompts_match_across_arms_and_vary_between_samples(self):
        staging = {'baseline_image': 'local', 'candidate_image': 'local'}
        watch = Mock()
        watch.samples = []
        watch.summary.return_value = {'gpu_peak_used_mib': 0}
        arms = []
        for target, label in [('baseline', 'control-before'), ('candidate', 'candidate'),
                              ('baseline', 'control-after')]:
            with patch.object(ollama, '_watched_command', return_value=b'a' * 64), \
                 patch.object(ollama, '_wait_for_gpu_load'), \
                 patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')), \
                 patch.object(ollama, '_http_json', return_value={}) as http:
                ollama._measure_arm(staging, target, self.root / 'model', 16384,
                                    [4096, 8192], 8, watch, label, self.root)
            arms.append([call.args[2]['prompt'] for call in http.call_args_list
                         if call.args[1] == '/api/generate'])
        self.assertEqual(arms[0], arms[1])
        self.assertEqual(arms[0], arms[2])
        # Warmup, four short samples and two prefills must diverge early.
        self.assertEqual(len(arms[0]), 7)
        self.assertEqual(len({prompt[:12] for prompt in arms[0]}), 7)

    def test_native_docker_cleanup_requires_successful_launch_and_uses_id(self):
        watch = Mock()
        container_id = 'a' * 64
        for mode in ('conflict', 'abort', 'stale_after_create'):
            def fake_cmd(w, cmd, **kwargs):
                if mode == 'conflict':
                    raise RuntimeError('name conflict')
                if mode == 'stale_after_create':
                    cidfile = Path(cmd[cmd.index('--cidfile') + 1])
                    cidfile.write_text(container_id + '\n')
                    raise RuntimeError('Memory probe stale')
                return container_id.encode()
            with self.subTest(mode=mode), patch.object(subprocess, 'run') as run, \
                 patch.object(ollama, '_watched_command', side_effect=fake_cmd), \
                 patch.object(ollama, '_http_json', side_effect=RuntimeError('abort')):
                expected = {'conflict': 'name conflict', 'abort': 'abort', 'stale_after_create': 'probe stale'}[mode]
                with self.assertRaisesRegex(RuntimeError, expected):
                    ollama._measure_arm({'baseline_image': 'local'}, 'baseline', self.root / 'model',
                                        4096, [], 8, watch, 'control-before', self.root)
                self.assertEqual([call.args[0] for call in run.call_args_list], [] if mode == 'conflict' else [
                    ['docker', 'logs', container_id], ['docker', 'rm', '-f', container_id],
                ])
                self.assertFalse((self.root / 'ollama-control-before.cid').exists())

    def test_sigterm_during_logs_preserves_id_until_removal(self):
        cid = 'b' * 64
        path = self.root / 'ollama-control-before.cid'
        calls = []

        def launch(*args, **kwargs):
            path.write_text(cid)
            return cid.encode()

        def docker(cmd, **kwargs):
            calls.append(cmd)
            if cmd[1] == 'logs':
                signal.raise_signal(signal.SIGTERM)
            return subprocess.CompletedProcess(cmd, 0, '', '')

        def interrupt(*_):
            raise SystemExit(143)

        previous = signal.signal(signal.SIGTERM, interrupt)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)
        with patch.object(ollama, '_watched_command', side_effect=launch), patch.object(
                ollama, '_http_json', side_effect=RuntimeError('abort')), patch.object(
                subprocess, 'run', side_effect=docker):
            with self.assertRaisesRegex(SystemExit, '143'):
                ollama._measure_arm({'baseline_image': 'local'}, 'baseline', self.root / 'model',
                                    4096, [], 8, Mock(), 'control-before', self.root)
        self.assertEqual(calls, [['docker', 'logs', cid], ['docker', 'rm', '-f', cid]])
        self.assertFalse(path.exists())
        self.assertIs(signal.getsignal(signal.SIGTERM), interrupt)

    def test_inherited_gpu_masks_and_explicit_zero(self):
        with patch.dict(os.environ, {'HIP_VISIBLE_DEVICES': '0,1'}, clear=True):
            with self.assertRaises(ValueError):
                harness.gpu_env_flags('default')
            os.environ.update(HIP_VISIBLE_DEVICES='1', CUDA_VISIBLE_DEVICES='2')
            with self.assertRaises(ValueError):
                harness.gpu_env_flags()
            os.environ['CUDA_VISIBLE_DEVICES'] = '1'
            self.assertIn('ROCR_VISIBLE_DEVICES=1', harness.gpu_env_flags())
            self.assertIn('HIP_VISIBLE_DEVICES=0', harness.gpu_env_flags(0))
            self.job['profile']['gpu'] = 0
            with self.assertRaisesRegex(ValueError, 'default GPU selection'):
                ollama.run(self.job, self.root)

    def test_gpu_selection_enforced_for_windows_and_native_docker(self):
        with patch.dict(os.environ, {'LABFLOW_GPU': '1'}), \
             patch.object(ollama, '_start_windows_memprobe') as probe, \
             patch.object(ollama, '_start_windows_server') as server:
            with self.assertRaisesRegex(ValueError, 'default GPU selection'):
                ollama.run(self.job, self.root)
            probe.assert_not_called()
            server.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'Unsupported GPU selection'):
            harness.rocm_sensor_command('test', 'image', self.root, native_linux=True, gpu='0,1')
        cmd = harness.rocm_sensor_command('test', 'image', self.root, native_linux=True, gpu='1')
        for flag in ('ROCR_VISIBLE_DEVICES=1', 'HIP_VISIBLE_DEVICES=1', 'CUDA_VISIBLE_DEVICES=1'):
            self.assertIn(flag, cmd)

    def test_windows_launcher_early_exit_fails_before_http_probe(self):
        probe = self.probe()
        watch = ollama._WindowsMemWatch(probe)
        self.addCleanup(harness.stop_sensor, probe, watch)
        deadline = time.monotonic() + 3
        while watch.last is None and time.monotonic() < deadline:
            time.sleep(.01)
        watch.check()
        exited = self.child('raise SystemExit(1)', stdin=subprocess.PIPE)
        exited.wait(timeout=4)
        def launch(exe, env, log):
            log.write_bytes(b'')
            return exited
        with patch.object(ollama, '_start_windows_server', side_effect=launch), \
             patch.object(ollama, '_http_json') as http_call:
            with self.assertRaisesRegex(RuntimeError, 'launcher exited early'):
                ollama._measure_arm({'mode': 'windows-rocm', 'baseline_exe': 'ollama.exe'}, 'baseline',
                                    self.root / 'model', 4096, [], 8, watch, 'control-before', self.root)
            http_call.assert_not_called()

    def test_sigterm_and_watch_failure_close_only_owned_server(self):
        for event in ('term', 'memory'):
            with self.subTest(event=event):
                probe = self.probe()
                server = self.child('import sys; sys.stdin.read()', stdin=subprocess.PIPE)
                other = self.child('import time; time.sleep(30)')
                previous = signal.getsignal(signal.SIGTERM)
                def launch(exe, env, log):
                    log.write_text('AUTOBENCH_SERVER_PID=123\\n')
                    return server
                def request(watch, path, *args, **kwargs):
                    if path == '/api/tags':
                        return {}
                    if event == 'term':
                        signal.raise_signal(signal.SIGTERM)
                    watch.trip('simulated probe failure')
                    return {}
                with patch.object(ollama, '_start_windows_memprobe', return_value=probe), \
                     patch.object(ollama, '_start_windows_server', side_effect=launch) as start, \
                     patch.object(ollama, '_watched_command'), patch.object(ollama, '_http_json', side_effect=request), \
                     patch.object(subprocess, 'run') as run:
                    with self.assertRaisesRegex(SystemExit if event == 'term' else RuntimeError,
                                                '143' if event == 'term' else 'simulated probe failure'):
                        ollama.run(self.job, self.root)
                    start.assert_called_once()
                    run.assert_not_called()
                self.assertIs(signal.getsignal(signal.SIGTERM), previous)
                self.assertIsNone(other.poll())
                self.assertEqual(server.poll(), 0)
                self.assertIsNotNone(probe.poll())
                self.assertFalse((self.root / 'result.json').exists())

    def test_dead_probe_interrupts_inflight_command(self):
        probe = self.probe()
        watch = ollama._WindowsMemWatch(probe)
        self.addCleanup(harness.stop_sensor, probe, watch)
        deadline = time.monotonic() + 3
        while watch.last is None and time.monotonic() < deadline:
            time.sleep(.01)
        watch.check()
        timer = threading.Timer(.15, probe.terminate)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaisesRegex(RuntimeError, 'probe exited unexpectedly'):
            ollama._watched_command(watch, [sys.executable, '-c', 'import time; time.sleep(15)'], timeout=4)

    def test_stale_sample_and_high_idle_memory_cannot_qualify_warmup(self):
        probe = self.probe()
        watch = ollama._WindowsMemWatch(probe)
        self.addCleanup(harness.stop_sensor, probe, watch)
        deadline = time.monotonic() + 3
        while watch.last is None and time.monotonic() < deadline:
            time.sleep(.01)
        watch.check()
        idle = watch.summary(0)['gpu_peak_used_mib']
        self.assertGreater(idle, 1500)
        now = watch.last
        with patch.object(ollama.time, 'monotonic', side_effect=[now, now, now + 6]):
            with self.assertRaisesRegex(RuntimeError, 'No fresh evidence'):
                ollama._wait_for_gpu_load(watch, 1, idle, self.root)
        watch.last -= 60
        with self.assertRaisesRegex(RuntimeError, 'probe stale'):
            watch.check()


if __name__ == '__main__':
    unittest.main()
