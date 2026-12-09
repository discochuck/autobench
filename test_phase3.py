"""Tests for Phase 3: single-GPU contention telemetry, VRAM preflight, and invalidation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from harness.backends import docker_device_flags
from harness.contention import (
    compute_reserve_mib,
    count_tdr_events,
    estimate_kv_bytes,
    evaluate_arm_contention,
    evaluate_run_contention,
    parse_wddm_counter_json,
    preflight_vram_check,
    sample_linux_fdinfo,
    sample_linux_sysfs_gpu,
    sample_nvidia_smi,
    should_rerun_invalid_arm,
)

MIB = 1024 * 1024


class ContentionTelemetryTests(unittest.TestCase):
    def test_wddm_counter_parsing_separates_benchmark_and_foreign(self):
        payload = {
            'CounterSamples': [
                {'Path': r'\\HOST\gpu adapter memory(luid_0x1)\dedicated usage', 'CookedValue': 6000 * MIB},
                {'Path': r'\\HOST\gpu process memory(pid_100_luid_0x1)\dedicated usage', 'CookedValue': 4500 * MIB},
                {'Path': r'\\HOST\gpu process memory(pid_100_luid_0x1)\shared usage', 'CookedValue': 20 * MIB},
                {'Path': r'\\HOST\gpu process memory(pid_200_luid_0x1)\dedicated usage', 'CookedValue': 700 * MIB},
                {'Path': r'\\HOST\gpu engine(pid_200_luid_0x1_engtype_3D)\utilization percentage', 'CookedValue': 2.5},
                {'Path': r'\\HOST\gpu process memory(pid_300_luid_0x1)\dedicated usage', 'CookedValue': 500 * MIB},
                {'Path': r'\\HOST\gpu engine(pid_300_luid_0x1_engtype_VideoDecode)\utilization percentage', 'CookedValue': 4.0},
            ]
        }
        pid_names = {100: 'vmmemWSL', 200: 'dwm', 300: 'chrome'}
        row = parse_wddm_counter_json(json.dumps(payload), pid_names=pid_names)
        self.assertEqual(row['bench_dedicated_mib'], 4500.0)
        self.assertEqual(row['bench_shared_mib'], 20.0)
        self.assertEqual(row['foreign_dedicated_mib'], 1200.0)
        self.assertEqual(row['foreign_3d_util_pct'], 6.5)
        self.assertEqual([p['name'] for p in row['foreign_vram_by_process']], ['dwm', 'chrome'])

    def test_tdr_event_parsing(self):
        raw = (
            'Event[0]:\n  Log Name: System\n  Source: Display\n  Date: 2026-12-09T09:10:00.000\n  Event ID: 4101\n'
            'Event[1]:\n  Log Name: System\n  Source: Display\n  Date: 2026-12-09T09:15:00.000\n  Event ID: 4101\n'
        )
        events = count_tdr_events(raw_output=raw)
        self.assertEqual(len(events), 2)
        self.assertEqual(count_tdr_events(raw_output=''), [])

    def test_linux_fdinfo_sysfs_and_nvidia_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp) / 'proc'
            (proc / '42' / 'fdinfo').mkdir(parents=True)
            (proc / '42' / 'comm').write_text('firefox\n')
            # Two fds sharing same drm-client-id should not double-count
            fd_txt = 'drm-client-id:\t7\ndrm-memory-vram:\t262144 KiB\n'
            (proc / '42' / 'fdinfo' / '10').write_text(fd_txt)
            (proc / '42' / 'fdinfo' / '11').write_text(fd_txt)
            rows = sample_linux_fdinfo(proc)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['name'], 'firefox')
            self.assertAlmostEqual(rows[0]['dedicated_mib'], 256.0, places=1)

            drm = Path(tmp) / 'drm'
            dev = drm / 'card0' / 'device'
            (dev / 'hwmon' / 'hwmon0').mkdir(parents=True)
            (dev / 'mem_info_vram_used').write_text(str(2048 * MIB))
            (dev / 'mem_info_vram_total').write_text(str(16384 * MIB))
            (dev / 'gpu_busy_percent').write_text('12\n')
            (dev / 'pp_dpm_sclk').write_text('0: 500Mhz\n1: 2400Mhz *\n')
            (dev / 'hwmon' / 'hwmon0' / 'temp1_input').write_text('64000\n')
            (dev / 'hwmon' / 'hwmon0' / 'power1_average').write_text('185000000\n')
            sysfs = sample_linux_sysfs_gpu(drm)
            self.assertEqual(sysfs['vram_used_mib'], 2048.0)
            self.assertEqual(sysfs['vram_free_mib'], 14336.0)
            self.assertEqual(sysfs['temp_c'], 64.0)
            self.assertEqual(sysfs['power_w'], 185.0)

        def fake_nv(cmd, timeout=10.0):
            return subprocess.CompletedProcess(cmd, 0, '1024, 15360, 16384, 5, 55, 42.5\n', '')

        nv = sample_nvidia_smi(runner=fake_nv)
        self.assertEqual(nv['vram_free_mib'], 15360.0)
        self.assertEqual(nv['power_w'], 42.5)

    def test_preflight_vram_and_kv_estimate(self):
        gguf_info = {
            'metadata': {
                'general.architecture': 'llama',
                'llama.block_count': 32,
                'llama.attention.head_count': 32,
                'llama.attention.head_count_kv': 8,
                'llama.embedding_length': 4096,
            },
            'full_attention_layers': list(range(32)),
        }
        kv_bytes = estimate_kv_bytes(gguf_info, 131072, kv_type='q4_0')
        self.assertGreater(kv_bytes, 0)
        self.assertEqual(compute_reserve_mib(is_display=False, foreign_peak_mib=100), 512.0)
        self.assertEqual(compute_reserve_mib(is_display=True, foreign_peak_mib=1200), 1800.0)
        self.assertEqual(compute_reserve_mib(is_display=True, foreign_peak_mib=200), 1536.0)

        # Refuse when free VRAM < model + KV + reserve, naming foreign processes
        res = preflight_vram_check(
            vram_total_mib=16384,
            vram_free_mib=6000,
            model_bytes=5500 * MIB,
            kv_bytes=1500 * MIB,
            is_display=True,
            foreign_vram_by_process=[{'name': 'chrome', 'dedicated_mib': 1100.0}],
        )
        self.assertEqual(res['decision'], 'refuse')
        self.assertIn('chrome', res['reason'])

        res_ok = preflight_vram_check(
            vram_total_mib=16384,
            vram_free_mib=12000,
            model_bytes=5500 * MIB,
            kv_bytes=1500 * MIB,
            is_display=True,
            foreign_vram_by_process=[{'name': 'dwm', 'dedicated_mib': 400.0}],
        )
        self.assertEqual(res_ok['decision'], 'allow')

    def test_arm_invalidation_and_cross_arm_warning(self):
        clean_samples = [
            {'foreign_dedicated_mib': 800, 'foreign_3d_util_pct': 1.0, 'bench_shared_mib': 10},
            {'foreign_dedicated_mib': 820, 'foreign_3d_util_pct': 1.5, 'bench_shared_mib': 15},
        ]
        ok = evaluate_arm_contention(clean_samples)
        self.assertFalse(ok['invalid'])

        demoted = evaluate_arm_contention([
            {'foreign_dedicated_mib': 800, 'foreign_3d_util_pct': 1.0, 'bench_shared_mib': 10},
            {'foreign_dedicated_mib': 800, 'foreign_3d_util_pct': 1.0, 'bench_shared_mib': 120},
        ])
        self.assertTrue(demoted['invalid'])
        self.assertTrue(any('demotion' in r for r in demoted['invalid_reasons']))

        tdr = evaluate_arm_contention(clean_samples, tdr_events_delta=1)
        self.assertTrue(tdr['invalid'])
        self.assertTrue(any('TDR' in r for r in tdr['invalid_reasons']))

        high3d = evaluate_arm_contention([
            {'foreign_dedicated_mib': 800, 'foreign_3d_util_pct': 12.0, 'bench_shared_mib': 10},
        ])
        self.assertTrue(high3d['invalid'])

        drift = evaluate_arm_contention(clean_samples, sentinel_drift_pct=4.5, sentinel_sigma_pct=1.0)
        self.assertTrue(drift['invalid'])

        # Cross-arm foreign VRAM drift > 256 MiB produces a warning
        arm_b = evaluate_arm_contention([
            {'foreign_dedicated_mib': 1200, 'foreign_3d_util_pct': 1.0, 'bench_shared_mib': 10},
        ])
        run_c = evaluate_run_contention([ok, arm_b])
        self.assertFalse(run_c['invalid'])
        self.assertTrue(any('Foreign VRAM changed' in w for w in run_c['warnings']))
        self.assertTrue(should_rerun_invalid_arm(2))
        self.assertFalse(should_rerun_invalid_arm(3))

    def test_backend_docker_device_flags_wsl_vs_linux(self):
        wsl_flags = docker_device_flags('rocm', platform_kind='wsl')
        self.assertIn('/dev/dxg', wsl_flags)
        lin_flags = docker_device_flags('rocm', platform_kind='linux-amd')
        self.assertIn('--device=/dev/kfd', lin_flags)


if __name__ == '__main__':
    unittest.main()
