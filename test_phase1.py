"""Tests for Phase 1: matched builds, effective config parsing, and environment/recipe schema."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import autobench
from harness.effective_config import (
    compare_effective_configs,
    explicit_perf_flags,
    parse_effective_config,
    parse_system_info,
)
from harness.environment import collect_environment, detect_platform

REPO = Path(__file__).resolve().parent


def _load_llama_engine():
    spec = importlib.util.spec_from_file_location('llama_engine_mod', REPO / 'adapters' / 'llama-engine.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LOG_OLD_B4500 = """
build: 4512 (a1b2c3d4) with cc (Ubuntu 13.2.0)
version: 4512 (a1b2c3d4)
system_info: AVX = 1 | AVX2 = 1 | AVX512 = 0 | HIP = 1 |
llm_load_tensors: offloaded 41/41 layers to GPU
llama_new_context_with_model: n_ctx      = 131072
llama_context: n_ctx      = 131072
llama_context: n_batch    = 512
llama_context: n_ubatch   = 256
llama_context: flash_attn = 1
llama_context: KV self size  = 2048.00 MiB, K (f16): 1024.00 MiB, V (f16): 1024.00 MiB
llama_kv_cache_init: KV self size = 2048.00 MiB (K: q8_0, V: q8_0)
main: n_threads = 8
srv: context shift is disabled
"""

LOG_NEW_V11 = """
version: 8320 (1579b0254)
system_info: n_threads = 8 (n_threads_batch = 8) / 16 | ROCm : ...
load_tensors: offloaded 41/41 layers to GPU
llama_context: n_ctx         = 131072
llama_context: n_ctx_per_seq (131072)
llama_context: n_batch       = 512
llama_context: n_ubatch      = 256
llama_context: flash_attn    = enabled
llama_context: type_k        = q8_0
llama_context: type_v        = q8_0
llama_context: kv_unified    = true
llama_context: swa_full      = false
llama_context: cache_reuse   = 0
llama_context: ctx_shift     = false
"""


class EffectiveConfigTests(unittest.TestCase):
    def test_parses_two_llama_cpp_log_versions_and_detects_drift(self):
        props = {'total_slots': 1, 'default_generation_settings': {'n_ctx': 131072}}
        eff_old = parse_effective_config(props, LOG_OLD_B4500, requested_args=['--cache-reuse', '0'])
        eff_new = parse_effective_config(props, LOG_NEW_V11, requested_args=['--cache-reuse', '0'])

        self.assertEqual(eff_old['n_ctx'], 131072)
        self.assertEqual(eff_old['n_batch'], 512)
        self.assertEqual(eff_old['n_ubatch'], 256)
        self.assertEqual(eff_old['flash_attn'], 'enabled')
        self.assertEqual(eff_old['type_k'], 'q8_0')
        self.assertEqual(eff_old['type_v'], 'q8_0')
        self.assertEqual(eff_old['n_gpu_layers_offloaded'], '41/41')
        self.assertEqual(eff_old['threads'], 8)
        self.assertFalse(eff_old['ctx_shift'])

        self.assertEqual(eff_new['flash_attn'], 'enabled')
        self.assertTrue(eff_new['kv_unified'])
        self.assertFalse(eff_new['swa_full'])
        self.assertEqual(eff_new['cache_reuse'], 0)

        # Drift in kv_unified / swa_full between versions is caught!
        matched, diffs = compare_effective_configs(eff_old, eff_new)
        self.assertFalse(matched)
        diff_keys = {d['key'] for d in diffs}
        self.assertIn('kv_unified', diff_keys)
        self.assertIn('swa_full', diff_keys)

        # Identical configs match cleanly
        matched_same, diffs_same = compare_effective_configs(eff_new, dict(eff_new))
        self.assertTrue(matched_same)
        self.assertEqual(diffs_same, [])

        # System info parsed
        sinfo = parse_system_info(LOG_NEW_V11)
        self.assertIn('8320', sinfo['version'])
        self.assertIn('ROCm', sinfo['system_info'])

    def test_explicit_perf_flags_pin_defaults_without_duplicating_overrides(self):
        flags = explicit_perf_flags({'default_engine_flags': ['--cache-type-k', 'q4_0']})
        self.assertIn('--flash-attn', flags)
        self.assertIn('--cache-type-v', flags)
        self.assertIn('--cache-reuse', flags)
        self.assertIn('--no-context-shift', flags)
        self.assertNotIn('--cache-type-k', flags)


class MatchedBuildTests(unittest.TestCase):
    def test_cmake_flags_and_recipe_no_hardcoded_gfx1201(self):
        mod = _load_llama_engine()
        flags_rocm, tgt_rocm = mod.build_cmake_flags({'backend': 'rocm'})
        self.assertIn('-DGGML_HIP=ON', flags_rocm)
        self.assertFalse(any('gfx1201' in f for f in flags_rocm))
        self.assertEqual(tgt_rocm, 'default')
        ik = mod.build_recipe_spec({'gpu_targets': 'gfx1100'}, 'ikawrakow/ik_llama.cpp')
        self.assertIn('-DAMDGPU_TARGETS=gfx1100', ik['cmake_flags'])
        self.assertIn('-DGGML_HIPBLAS=ON', ik['cmake_flags'])
        self.assertIn('-DLLAMA_BUILD_EXAMPLES=ON', ik['cmake_flags'])

        flags_cuda, tgt_cuda = mod.build_cmake_flags({'backend': 'cuda', 'gpu_targets': '89'})
        self.assertIn('-DGGML_CUDA=ON', flags_cuda)
        self.assertIn('-DCMAKE_CUDA_ARCHITECTURES=89', flags_cuda)
        self.assertEqual(tgt_cuda, '89')

        df = mod.render_dockerfile('builder:1', 'base:1', flags_rocm, 4, 'a' * 40, 'r' * 64, temporary=False)
        self.assertIn('CMakeCache.txt', df)
        self.assertIn('autobench.recipe_sha256', df)
        self.assertIn('autobench.temporary="false"', df)

    def test_baseline_build_cache_reuses_matching_recipe_and_invalidates_on_change(self):
        mod = _load_llama_engine()
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / 'build-cache.json'
            rev = 'a' * 40
            rec = 'b' * 64
            img = 'sha256:' + 'c' * 64
            mod._store_cached_build(cache_file, rev, rec, {'image_id': img, 'recipe_sha256': rec})
            fake_info = {
                'Id': img,
                'Config': {'Labels': {'org.opencontainers.image.revision': rev, 'autobench.recipe_sha256': rec}},
            }
            with patch.object(mod, 'image_info', return_value=fake_info):
                hit = mod._lookup_cached_build(cache_file, rev, rec)
                self.assertIsNotNone(hit)
                self.assertEqual(hit['image_id'], img)
                miss = mod._lookup_cached_build(cache_file, rev, 'd' * 64)
                self.assertIsNone(miss)


class EnvironmentAndRecipeTests(unittest.TestCase):
    def test_detect_platform_variants(self):
        wsl_uname = platform.uname_result('Linux', 'h', '6.6.36.3-microsoft-standard-WSL2', '#1', 'x86_64')
        self.assertEqual(detect_platform(uname=wsl_uname, env={}, path_exists=lambda _: False), 'wsl')
        lin_uname = platform.uname_result('Linux', 'h', '6.8.0-generic', '#1', 'x86_64')
        self.assertEqual(
            detect_platform(uname=lin_uname, env={}, path_exists=lambda p: p == '/dev/kfd', which=lambda _: None),
            'linux-amd',
        )
        self.assertEqual(
            detect_platform(uname=lin_uname, env={}, path_exists=lambda p: p == '/dev/nvidiactl', which=lambda _: None),
            'linux-nvidia',
        )

    def test_collect_environment_wsl_fixture_and_missing_graceful(self):
        wsl_uname = platform.uname_result('Linux', 'h', '6.6.36.3-microsoft-standard-WSL2', '#1', 'x86_64')
        vc_json = json.dumps([
            {
                'Name': 'AMD Radeon RX 9070 XT',
                'PNPDeviceID': 'PCI\\VEN_1002&DEV_7550',
                'DriverVersion': '32.0.13031.1015',
                'AdapterRAM': 17179869184,
                'CurrentHorizontalResolution': 3840,
                'CurrentVerticalResolution': 2160,
                'CurrentRefreshRate': 120,
            }
        ])
        tdr_out = '\nHKEY_LOCAL_MACHINE\\...\\GraphicsDrivers\n    TdrDelay    REG_DWORD    0x14\n    TdrLevel    REG_DWORD    0x3\n'

        def fake_runner(cmd, timeout=10.0):
            exe = cmd[0]
            if exe == 'docker':
                return subprocess.CompletedProcess(cmd, 0, '27.3.1\n', '')
            if exe == 'wsl.exe':
                return subprocess.CompletedProcess(cmd, 0, 'WSL version: 2.3.26.0\nWindows version: 10.0.26100.2605\n', '')
            if 'powercfg' in exe:
                return subprocess.CompletedProcess(cmd, 0, 'Power Scheme GUID: 8c5e7fda  (High performance)\n', '')
            if exe == 'powershell.exe':
                return subprocess.CompletedProcess(cmd, 0, vc_json, '')
            if exe == 'reg.exe':
                return subprocess.CompletedProcess(cmd, 0, tdr_out, '')
            return subprocess.CompletedProcess(cmd, 1, '', 'not found')

        env = collect_environment(
            runner=fake_runner,
            platform_kind='wsl',
            uname=wsl_uname,
            proc_cpuinfo='model name\t: AMD Ryzen 9 9950X\n',
            proc_meminfo='MemTotal:       65536000 kB\n',
        )
        self.assertEqual(env['platform_kind'], 'wsl')
        self.assertEqual(env['gpu']['name'], 'AMD Radeon RX 9070 XT')
        self.assertEqual(env['gpu']['driver_version'], '32.0.13031.1015')
        self.assertEqual(env['tdr_delay_s'], 20)
        self.assertEqual(env['tdr_level'], 3)
        self.assertEqual(env['displays'], [{'resolution': '3840x2160', 'refresh_hz': 120}])
        self.assertEqual(env['container_runtime_version'], '27.3.1')

        # Missing commands record 'unavailable: ...' without raising
        def failing_runner(cmd, timeout=10.0):
            raise FileNotFoundError(f'missing {cmd[0]}')

        env_fail = collect_environment(
            runner=failing_runner, platform_kind='wsl', uname=wsl_uname,
            proc_cpuinfo='', proc_meminfo='',
        )
        self.assertTrue(str(env_fail['gpu']['name']).startswith('unavailable:'))
        self.assertTrue(str(env_fail['tdr_delay_s']).startswith('unavailable:'))

    def test_canonical_recipe_has_part5_blocks_and_legacy_keys(self):
        summary = {
            'schema_version': 2,
            'status': 'improved',
            'elapsed_seconds': 42.5,
            'host': {'system': 'Linux', 'release': '6.6', 'machine': 'x86_64'},
            'environment': {'platform_kind': 'wsl', 'gpu': {'name': 'RX 9070 XT'}},
            'job': {
                'source': 'github.com/ggml-org/llama.cpp',
                'release': {'label': 'v1.1.1', 'revision': 'a' * 40},
                'profile': {
                    'backend': 'rocm',
                    'context_size': 131072,
                    'gpu_layers': 99,
                    'baseline': {'revision': 'b' * 40, 'model_sha256': 'c' * 64},
                },
            },
            'result': {'verdict': 'improved', 'metrics': {'Decode': {'baseline': 50, 'matched': 55}}},
        }
        recipe = autobench.build_canonical_recipe('j' * 64, summary)
        self.assertEqual(recipe['schema_version'], 2)
        for key in ('run', 'subject', 'config', 'workload', 'design', 'environment', 'lease', 'verdict', 'metrics'):
            self.assertIn(key, recipe)
        self.assertEqual(recipe['subject']['baseline']['model']['sha256'], 'c' * 64)
        self.assertEqual(recipe['environment']['gpu']['name'], 'RX 9070 XT')


if __name__ == '__main__':
    unittest.main()
