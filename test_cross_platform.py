"""Cross-platform tests: Windows, macOS (Apple Silicon/Metal), WSL, Linux, and Docker-free native-llama."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest

from harness.compat import acquire_file_lock, default_user_dirs, release_file_lock
from harness.contention import sample_macos_memory
from harness.environment import collect_environment, detect_platform

REPO = Path(__file__).resolve().parent


FAKE_LLAMA_SERVER_CODE = f"""#!{sys.executable}
import json, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
port = int(args[args.index('--port') + 1])
speed = float(sys.argv[0].endswith('cand') or 'cand' in Path(sys.argv[0]).name) if False else 1.0
from pathlib import Path
tag = Path(__file__).stem
mult = 1.08 if 'cand' in tag else 1.0

print('version: 8320 (fake)', flush=True)
print('load_tensors: offloaded 41/41 layers to GPU', flush=True)
print('llama_context: n_ctx = 131072', flush=True)
print('llama_context: n_batch = 512', flush=True)
print('llama_context: n_ubatch = 256', flush=True)
print('llama_context: flash_attn = enabled', flush=True)
print('llama_context: type_k = f16', flush=True)
print('llama_context: type_v = f16', flush=True)
print('llama_context: cache_reuse = 0', flush=True)
print('llama_context: ctx_shift = false', flush=True)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == '/health':
            body = {{'status': 'ok'}}
        elif self.path == '/props':
            body = {{'total_slots': 1, 'default_generation_settings': {{'n_ctx': 131072}}}}
        else:
            body = {{}}
        raw = json.dumps(body).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)
    def do_POST(self):
        raw_in = self.rfile.read(int(self.headers.get('Content-Length', '0')))
        req = json.loads(raw_in) if raw_in else {{}}
        if self.path == '/tokenize':
            words = req.get('content', '').split()
            raw = json.dumps({{'tokens': list(range(1, len(words) + 1))}}).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)
            return
        if self.path == '/completion':
            prompt = req.get('prompt') or []
            n_pred = int(req.get('n_predict', 1))
            self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
            self.wfile.write(('data: ' + json.dumps({{'content': 'a', 'tokens': [1]}}) + '\\n\\n').encode())
            self.wfile.write(('data: ' + json.dumps({{'content': 'b', 'tokens': [2]}}) + '\\n\\n').encode())
            final = {{
                'stop': True,
                'timings': {{
                    'prompt_n': len(prompt),
                    'cache_n': 0,
                    'predicted_n': n_pred,
                    'prompt_ms': 100.0,
                    'prompt_per_second': 1000.0 * mult,
                    'predicted_per_second': 50.0 * mult,
                }},
            }}
            self.wfile.write(('data: ' + json.dumps(final) + '\\n\\n').encode())
            return

HTTPServer(('127.0.0.1', port), H).serve_forever()
"""


class CrossPlatformTests(unittest.TestCase):
    def test_detect_and_collect_native_windows_and_macos(self):
        win_u = platform.uname_result('Windows', 'PC', '11', '10.0.26100', 'AMD64')
        self.assertEqual(detect_platform(uname=win_u, env={}, path_exists=lambda _: False), 'windows')

        vc_json = json.dumps({
            'Name': 'NVIDIA GeForce RTX 4090',
            'PNPDeviceID': 'PCI\\VEN_10DE&DEV_2684',
            'DriverVersion': '32.0.15.6094',
            'AdapterRAM': 25769803776,
            'CurrentHorizontalResolution': 2560,
            'CurrentVerticalResolution': 1440,
            'CurrentRefreshRate': 144,
        })

        def win_runner(cmd, timeout=10.0):
            exe = cmd[0].lower()
            if 'docker' in exe:
                return subprocess.CompletedProcess(cmd, 1, '', 'no docker')
            if 'powercfg' in exe:
                return subprocess.CompletedProcess(cmd, 0, 'Power Scheme GUID: high\n', '')
            if 'reg.exe' in exe:
                return subprocess.CompletedProcess(cmd, 0, '    TdrDelay REG_DWORD 0xa\n', '')
            if 'powershell' in exe:
                body = cmd[-1]
                if 'Win32_Processor' in body:
                    return subprocess.CompletedProcess(cmd, 0, 'AMD Ryzen 9 7950X\n', '')
                if 'Win32_ComputerSystem' in body:
                    return subprocess.CompletedProcess(cmd, 0, '68719476736\n', '')
                return subprocess.CompletedProcess(cmd, 0, vc_json, '')
            return subprocess.CompletedProcess(cmd, 1, '', 'err')

        env_w = collect_environment(runner=win_runner, platform_kind='windows', uname=win_u)
        self.assertEqual(env_w['platform_kind'], 'windows')
        self.assertEqual(env_w['cpu'], 'AMD Ryzen 9 7950X')
        self.assertEqual(env_w['ram_bytes'], 68719476736)
        self.assertEqual(env_w['gpu']['name'], 'NVIDIA GeForce RTX 4090')
        self.assertEqual(env_w['tdr_delay_s'], 10)
        self.assertEqual(env_w['displays'], [{'resolution': '2560x1440', 'refresh_hz': 144}])

        # macOS Apple Silicon (Metal)
        mac_u = platform.uname_result('Darwin', 'Mac', '24.1.0', 'Darwin Kernel', 'arm64')
        self.assertEqual(detect_platform(uname=mac_u, env={}, path_exists=lambda _: False), 'darwin')
        sp_json = json.dumps({
            'SPDisplaysDataType': [{
                'sppci_model': 'Apple M4 Max',
                'spdisplays_mtlgfw': 'Metal 3',
                'spdisplays_ndrvs': [{'_spdisplays_resolution': '3456 x 2234'}],
            }]
        })

        def mac_runner(cmd, timeout=10.0):
            if cmd == ['sw_vers', '-productVersion']:
                return subprocess.CompletedProcess(cmd, 0, '15.2\n', '')
            if cmd == ['sw_vers', '-buildVersion']:
                return subprocess.CompletedProcess(cmd, 0, '24C101\n', '')
            if cmd == ['sysctl', '-n', 'machdep.cpu.brand_string']:
                return subprocess.CompletedProcess(cmd, 0, 'Apple M4 Max\n', '')
            if cmd == ['sysctl', '-n', 'hw.memsize']:
                return subprocess.CompletedProcess(cmd, 0, str(128 * 1024**3) + '\n', '')
            if cmd == ['pmset', '-g', 'batt']:
                return subprocess.CompletedProcess(cmd, 0, "Now drawing from 'AC Power'\n", '')
            if cmd == ['pmset', '-g', 'therm']:
                return subprocess.CompletedProcess(cmd, 0, 'CPU_Speed_Limit = 100\n', '')
            if cmd == ['vm_stat']:
                return subprocess.CompletedProcess(
                    cmd, 0,
                    'Mach Virtual Memory Statistics: (page size of 16384 bytes)\n'
                    'Pages free: 4000000.\nPages inactive: 1000000.\nPages wired down: 500000.\n',
                    '',
                )
            if cmd[:2] == ['system_profiler', 'SPDisplaysDataType']:
                return subprocess.CompletedProcess(cmd, 0, sp_json, '')
            return subprocess.CompletedProcess(cmd, 1, '', 'unavailable')

        env_m = collect_environment(runner=mac_runner, platform_kind='darwin', uname=mac_u)
        self.assertEqual(env_m['platform_kind'], 'darwin')
        self.assertEqual(env_m['gpu']['name'], 'Apple M4 Max')
        self.assertEqual(env_m['gpu']['runtime'], 'Metal 3')
        self.assertEqual(env_m['os_build'], 'macOS 15.2 (24C101)')
        self.assertEqual(env_m['displays'], [{'resolution': '3456 x 2234', 'refresh_hz': None}])

        mac_mem = sample_macos_memory(runner=mac_runner)
        self.assertTrue(mac_mem['unified_memory'])
        self.assertGreater(mac_mem['vram_free_mib'], 70000)
        self.assertEqual(mac_mem['cpu_speed_limit_pct'], 100)

    def test_cross_platform_file_lock_and_user_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'test.lock'
            with p.open('a+') as fh:
                acquire_file_lock(fh, blocking=False)
                release_file_lock(fh)
        cfg_d, st_d = default_user_dirs('autobench')
        self.assertEqual(cfg_d.name, 'autobench')
        self.assertEqual(st_d.name, 'autobench')

    def test_native_llama_adapter_docker_free_abba_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_bin = root / ('llama_base.py' if sys.platform == 'win32' else 'llama_base')
            cand_bin = root / ('llama_cand.py' if sys.platform == 'win32' else 'llama_cand')
            for p in (base_bin, cand_bin):
                revision = ('a' if p == base_bin else 'b') * 40
                p.write_text(FAKE_LLAMA_SERVER_CODE.replace('args = sys.argv[1:]',
                    f"if '--version' in sys.argv: print('version: 1234 ({revision})'); sys.exit()\nargs = sys.argv[1:]"))
                p.chmod(0o755)
            if sys.platform == 'win32':
                b_cmd = root / 'llama_base.cmd'
                c_cmd = root / 'llama_cand.cmd'
                b_cmd.write_text(f'@"{sys.executable}" "{base_bin}" %*\r\n')
                c_cmd.write_text(f'@"{sys.executable}" "{cand_bin}" %*\r\n')
                base_bin, cand_bin = b_cmd, c_cmd

            model = root / 'fake.gguf'
            import struct
            model.write_bytes(b'GGUF' + struct.pack('<IQQQ', 3, 1, 0, 17) + b'token_embd.weight' +
                              struct.pack('<IQIQ', 1, 1, 0, 0) + bytes(128))
            out = root / 'run'
            out.mkdir()
            job_file = out / 'job.json'
            job_file.write_text(json.dumps({
                'source': 'github.com/ggml-org/llama.cpp',
                'release': {'label': 'v2', 'revision': 'b' * 40},
                'model_path': str(model),
                'profile': {
                    'baseline_bin': str(base_bin),
                    'candidate_bin': str(cand_bin),
                    'context_size': 131072,
                    'prefill_lengths': [64],
                    'prefill_repeats': 2,
                    'context_decode_tokens': 16,
                    'blocks': 2,
                    'baseline': {'revision': 'a' * 40},
                },
            }))
            env = dict(os.environ, AUTOBENCH_LEASE='local')
            proc = subprocess.run(
                [sys.executable, str(REPO / 'adapters' / 'native-llama.py'), str(job_file), str(out)],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads((out / 'result.json').read_text())
            self.assertTrue(res['config']['effective_match'])
            self.assertEqual(res['design']['blocks'], 2)
            prefill_samples = [s for s in res['samples'] if s['metric'] == 'prefill']
            self.assertEqual(len(prefill_samples), 8)  # 4 launches x 2 reps
            self.assertGreater(res['metrics']['64 prefill']['matched'], res['metrics']['64 prefill']['baseline'])


if __name__ == '__main__':
    unittest.main()
