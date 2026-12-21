"""Unit tests for Phase 1 baseline parity, residency, quality, and profile_id isolation fixes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import autobench
from adapters.benchmark_workloads import quality_suite_passed, quality_suite_status
from autobench_stats import SUITE_REVISION_DEFAULT, reps_for_suite
from harness.contention import (
    estimate_kv_bytes,
    evaluate_arm_contention,
    parse_wddm_counter_json,
)
from harness.effective_config import (
    compare_effective_configs,
    parse_effective_config,
    parse_effective_config_with_provenance,
    parse_placement_and_residency,
)
from harness.history import ProfileHistory
from harness.quality import (
    compare_logprobs_nprobs,
    judge_kld,
    niah_lengths_for_ctx,
    parse_llama_perplexity_kld,
    run_kld_check,
    run_niah_matrix,
)
from harness.screen import evaluate_run, measure_screen, timing_samples
from harness.suites import execute_suite
import leaderboard

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


class ContentionAndResidencyTests(unittest.TestCase):
    def test_estimate_kv_bytes_handles_inkling_loop_array_heads_and_exact_encodings(self):
        # Inkling-2-Mini metadata: 24 physical blocks, loop 6..18 x3 => 48 logical visits (8 global, 40 SWA-1024)
        swa_pat = [True] * 24
        for idx in (5, 11, 17, 23):
            swa_pat[idx] = False
        inkling_info = {
            'metadata': {
                'general.architecture': 'inkling2_loop',
                'inkling2_loop.block_count': 24,
                'inkling2_loop.embedding_length': 2304,
                'inkling2_loop.attention.head_count': [24] * 24,
                'inkling2_loop.attention.head_count_kv': [8] * 24,
                'inkling2_loop.attention.key_length': 128,
                'inkling2_loop.attention.value_length': 128,
                'inkling2_loop.attention.sliding_window': 1024,
                'inkling2_loop.attention.sliding_window_pattern': swa_pat,
                'inkling2_loop.loop.start': 6,
                'inkling2_loop.loop.end': 18,
                'inkling2_loop.loop.count': 3,
                'inkling2_loop.shortconv.l_cache': 4,
            },
            'full_attention_layers': [5, 11, 17, 23],
        }
        fp8_64k = estimate_kv_bytes(inkling_info, 65536, kv_type='fp8_e4m3')
        tfq8_64k = estimate_kv_bytes(inkling_info, 65536, kv_type='tf_q8_head128')
        q8_64k = estimate_kv_bytes(inkling_info, 65536, kv_type='ggml_q8_0')
        f16_64k = estimate_kv_bytes(inkling_info, 65536, kv_type='f16')
        # Global payload alone: 1.00, 1.03125, 1.0625, 2.00 GiB (+ 40 SWA-1024 visits + shortconv)
        self.assertGreater(fp8_64k, GIB)
        self.assertLess(fp8_64k, tfq8_64k)
        self.assertLess(tfq8_64k, q8_64k)
        self.assertLess(q8_64k, f16_64k)
        self.assertGreater(f16_64k, 2 * GIB)

    def test_wddm_adapter_luid_filtering_and_no_synthesized_zeros(self):
        luid_target = 'luid_0x00000000_0x00012345_phys_0'
        luid_igpu = 'luid_0x00000000_0x00099999_phys_0'
        payload = {
            'CounterSamples': [
                {'Path': rf'\\HOST\gpu adapter memory({luid_target})\dedicated usage', 'CookedValue': 8000 * MIB},
                {'Path': rf'\\HOST\gpu adapter memory({luid_igpu})\dedicated usage', 'CookedValue': 900 * MIB},
                {'Path': rf'\\HOST\gpu process memory(pid_100_{luid_target})\dedicated usage', 'CookedValue': 7000 * MIB},
                {'Path': rf'\\HOST\gpu process memory(pid_100_{luid_target})\shared usage', 'CookedValue': 24 * MIB},
                {'Path': rf'\\HOST\gpu process memory(pid_200_{luid_target})\dedicated usage', 'CookedValue': 500 * MIB},
                {'Path': rf'\\HOST\gpu process memory(pid_999_{luid_igpu})\dedicated usage', 'CookedValue': 800 * MIB},
            ]
        }
        row = parse_wddm_counter_json(
            json.dumps(payload),
            pid_names={100: 'llama-server', 200: 'dwm', 999: 'browser'},
            adapter_luid=luid_target,
            bench_pids={100},
        )
        self.assertEqual(row['adapter_dedicated_mib'], 8000.0)
        self.assertEqual(row['bench_dedicated_mib'], 7000.0)
        self.assertEqual(row['bench_shared_mib'], 24.0)
        self.assertEqual(row['foreign_dedicated_mib'], 500.0)
        self.assertTrue(row['valid_memory_sample'])

        # Utilization-only / missing CookedValue frame must NOT synthesize valid zero shared usage
        util_only = {
            'CounterSamples': [
                {'Path': rf'\\HOST\gpu engine(pid_200_{luid_target}_engtype_3d)\utilization percentage', 'CookedValue': 1.0},
                {'Path': rf'\\HOST\gpu process memory(pid_100_{luid_target})\shared usage', 'CookedValue': None},
            ]
        }
        bad = parse_wddm_counter_json(json.dumps(util_only), pid_names={100: 'llama-server', 200: 'dwm'}, adapter_luid=luid_target)
        self.assertIsNone(bad['adapter_dedicated_mib'])
        self.assertIsNone(bad['bench_shared_mib'])
        self.assertFalse(bad['valid_memory_sample'])
        self.assertEqual(bad['malformed_values'], 1)

        ev = evaluate_arm_contention([bad, bad], require_telemetry=True)
        self.assertTrue(ev['invalid'])
        self.assertEqual(ev['residency_telemetry_status'], 'residency_unverified')

        # Board dedicated peak reserve gate catches exceeding total - reserve
        over = evaluate_arm_contention(
            [
                {'adapter_dedicated_mib': 15200.0, 'foreign_dedicated_mib': 800.0, 'foreign_3d_util_pct': 0.5, 'bench_shared_mib': 10.0, 'valid_memory_sample': True},
                {'adapter_dedicated_mib': 15200.0, 'foreign_dedicated_mib': 800.0, 'foreign_3d_util_pct': 0.5, 'bench_shared_mib': 12.0, 'valid_memory_sample': True},
            ],
            vram_total_mib=16384.0,
            is_display=True,
            require_telemetry=True,
        )
        self.assertTrue(over['invalid'])
        self.assertTrue(any('reserve ceiling' in r for r in over['invalid_reasons']))

    def test_wsl2_vmwp_attribution_and_post_load_shared_baseline(self):
        luid_target = 'luid_0x00000000_0x00010646_phys_0'
        payload = {
            'CounterSamples': [
                {'Path': rf'\\HOST\gpu adapter memory({luid_target})\dedicated usage', 'CookedValue': 7489 * MIB},
                {'Path': rf'\\HOST\gpu process memory(pid_6092_{luid_target})\dedicated usage', 'CookedValue': 6385 * MIB},
                {'Path': rf'\\HOST\gpu process memory(pid_6092_{luid_target})\shared usage', 'CookedValue': 106 * MIB},
                {'Path': rf'\\HOST\gpu engine(pid_6092_{luid_target}_engtype_3d)\utilization percentage', 'CookedValue': 18.5},
                {'Path': rf'\\HOST\gpu engine(pid_4_{luid_target}_engtype_3d)\utilization percentage', 'CookedValue': 5.4},
                {'Path': rf'\\HOST\gpu process memory(pid_2144_{luid_target})\dedicated usage', 'CookedValue': 687 * MIB},
            ]
        }
        row = parse_wddm_counter_json(
            json.dumps(payload),
            pid_names={6092: 'vmwp', 4: 'System', 2144: 'dwm'},
            adapter_luid=luid_target,
        )
        self.assertEqual(row['bench_dedicated_mib'], 6385.0)
        self.assertEqual(row['bench_shared_mib'], 106.0)
        self.assertEqual(row['foreign_dedicated_mib'], 687.0)
        self.assertEqual(row['foreign_3d_util_pct'], 0.0)
        self.assertTrue(row['valid_memory_sample'])

        # Startup ROCm staging jump (6.7 -> 105 MiB) followed by steady 105..107 MiB must NOT false-trip demotion
        steady = evaluate_arm_contention(
            [
                {'adapter_dedicated_mib': 1100.0, 'bench_dedicated_mib': 45.0, 'bench_shared_mib': 6.7, 'foreign_dedicated_mib': 900.0, 'foreign_3d_util_pct': 0.0, 'valid_memory_sample': True},
                {'adapter_dedicated_mib': 7489.0, 'bench_dedicated_mib': 6385.0, 'bench_shared_mib': 105.0, 'foreign_dedicated_mib': 900.0, 'foreign_3d_util_pct': 0.0, 'valid_memory_sample': True},
                {'adapter_dedicated_mib': 7489.0, 'bench_dedicated_mib': 6385.0, 'bench_shared_mib': 106.0, 'foreign_dedicated_mib': 900.0, 'foreign_3d_util_pct': 0.0, 'valid_memory_sample': True},
                {'adapter_dedicated_mib': 7489.0, 'bench_dedicated_mib': 6385.0, 'bench_shared_mib': 107.5, 'foreign_dedicated_mib': 900.0, 'foreign_3d_util_pct': 0.0, 'valid_memory_sample': True},
            ],
            vram_total_mib=16191.5,
            is_display=True,
            require_telemetry=True,
        )
        self.assertFalse(steady['invalid'])
        self.assertEqual(steady['bench_shared_usage_growth'], 2.5)
        self.assertEqual(steady['residency_telemetry_status'], 'verified')

        # Long steady run with 1-sample teardown transient stays valid, while sustained demotion still fails
        def _pt(ded, shr):
            return {'adapter_dedicated_mib': ded + 1000.0, 'bench_dedicated_mib': ded, 'bench_shared_mib': shr,
                    'foreign_dedicated_mib': 900.0, 'foreign_3d_util_pct': 0.0, 'valid_memory_sample': True}
        long_clean = [_pt(8600.0, 36.0), _pt(10230.0, 146.0), _pt(10320.0, 190.0)] + [_pt(10320.0, 205.0)] * 20 + [_pt(10320.0, 405.0)]
        ev_clean = evaluate_arm_contention(long_clean, vram_total_mib=16191.5, is_display=True, require_telemetry=True)
        self.assertFalse(ev_clean['invalid'])
        long_demote = [_pt(10320.0, 146.0), _pt(10320.0, 205.0)] + [_pt(10320.0, 205.0)] * 10 + [_pt(10320.0, 420.0)] * 5
        ev_demote = evaluate_arm_contention(long_demote, vram_total_mib=16191.5, is_display=True, require_telemetry=True)
        self.assertTrue(ev_demote['invalid'])
        self.assertTrue(any('demotion' in r for r in ev_demote['invalid_reasons']))


class EffectiveConfigAndPlacementTests(unittest.TestCase):
    def test_ollama_kv_log_and_cpu_mapped_embedding_classification(self):
        ollama_log = (
            'load_tensors: offloading output layer to GPU\n'
            'load_tensors: offloading 31 repeating layers to GPU\n'
            'load_tensors: offloaded 33/33 layers to GPU\n'
            'load_tensors:   CPU_Mapped model buffer size =   545.63 MiB\n'
            'load_tensors:        ROCm0 model buffer size =  4861.28 MiB\n'
            'llama_context: n_seq_max             = 1\n'
            'llama_context: n_ctx                 = 131072\n'
            'llama_context: n_ctx_seq             = 131072\n'
            'llama_context: flash_attn            = enabled\n'
            'llama_kv_cache:      ROCm0 KV buffer size =  1152.00 MiB\n'
            'llama_kv_cache: size = 1152.00 MiB (131072 cells,   8 layers,  1/1 seqs), K (q4_0):  576.00 MiB, V (q4_0):  576.00 MiB\n'
        )
        bundle = parse_effective_config_with_provenance({}, ollama_log, engine='ollama')
        eff = bundle['values']
        self.assertEqual(eff['type_k'], 'q4_0')
        self.assertEqual(eff['type_v'], 'q4_0')
        self.assertEqual(eff['n_ctx'], 131072)
        self.assertEqual(eff['n_ctx_per_slot'], 131072)
        self.assertEqual(eff['n_parallel'], 1)
        # 33/33 layers + 545.63 MiB CPU_Mapped must classify as gpu_compute_cpu_input_embed, NEVER all_vram
        self.assertEqual(bundle['residency_class'], 'gpu_compute_cpu_input_embed')
        self.assertEqual(bundle['placement']['input_embeddings_device']['value'], 'cpu_mmap')
        self.assertEqual(bundle['placement']['output_head_device']['value'], 'gpu')

        # CPU output head must classify as host_offloaded
        cpu_out = parse_placement_and_residency(
            'load_tensors: output layer assigned to CPU\n'
            'load_tensors: offloaded 32/33 layers to GPU\n'
            'llama_kv_cache: ROCm0 KV buffer size = 1152.00 MiB\n'
        )
        self.assertEqual(cpu_out['residency_class'], 'host_offloaded')

        # Maya offload log must classify as host_offloaded
        maya_off = parse_placement_and_residency(
            'experts in pinned (mmap+register) memory: 14.7 GiB\n'
            'INFO engine=ik2 kv=fp8 ctx=131072 path=offload\n',
            engine='maya',
            is_moe=True,
        )
        self.assertEqual(maya_off['residency_class'], 'host_offloaded')

        # Maya GPU-resident expert pool (path=cache + every expert stays in VRAM + kv_ram=0) => all_vram
        maya_res = parse_placement_and_residency(
            'experts 9.6 GiB, dense weights 0.9 GiB as blocks, K / V cache 0.8 GiB, 14.7 GiB free: every expert stays in VRAM\n'
            'kv cache: FP8 E4M3 (0.80 GiB across 48 layer visits)\n'
            'dense weights in VRAM: 7.6 s; GPU 0: 12.6 GiB of 15.8 free\n'
            'expert cache, GPU 0: 3072 slots across 4 pools (9.6 GiB); load 8.2 s in all\n'
            'INFO engine=ik2 kv=fp8 ctx=36864 drafting=off experts=3072 parallel=1 path=cache\n'
            'VRAM dev=0 total=16977985536 free=1931374592 weights=1342246912 kv=855638016 kv_ram=0 pool=10298327040\n',
            engine='maya',
            is_moe=True,
        )
        self.assertEqual(maya_res['residency_class'], 'all_vram')

        # Maya kv_ram > 0 must classify as host_offloaded
        maya_kvram = parse_placement_and_residency(
            'dense weights in VRAM: 7.6 s\n'
            'every expert stays in VRAM\n'
            'INFO engine=ik2 kv=fp8 ctx=131072 path=cache\n'
            'VRAM dev=0 kv=855638016 kv_ram=536870912\n',
            engine='maya',
            is_moe=True,
        )
        self.assertEqual(maya_kvram['residency_class'], 'host_offloaded')

        # Strata real GGUF compact trunk log => gpu_compute_cpu_input_embed + mixed_gguf_raw_and_sk_transcode
        strata_gguf = parse_placement_and_residency(
            '[kv] hip: K/V cache fp16 (--kv given)\n'
            '[ink-hip] native lossless GGUF_RAW GPU kernels active for 1664/3072 experts (zero S_K transcode)\n'
            '[ink-hip] compact GGUF trunk: embedding in pinned host RAM, trunk in the card 1780 MiB\n'
            '[ink-hip] expert codec classes over 24 layers: gate_up S_K 11 / SF4 0 / MX8 0 / other (GGUF or mixed) 13; down S_K 11 / SF4 0 / MX8 0 / other 13\n',
            engine='strata',
            is_moe=True,
        )
        self.assertEqual(strata_gguf['residency_class'], 'gpu_compute_cpu_input_embed')
        self.assertEqual(strata_gguf['placement']['input_embeddings_device']['value'], 'host_pinned')
        self.assertEqual(strata_gguf['weight_transform'], 'mixed_gguf_raw_and_sk_transcode')

        # Strata expert spill to RAM under --vram-experts-gb cap => host_offloaded
        strata_spill = parse_placement_and_residency(
            '[kv] hip: K/V cache fp16 (--kv given)\n'
            '[ink-hip] 394 experts (0.90 GiB, transcoded) did not fit --vram-experts-gb / --ram-experts-gb: keeping them in RAM instead of re-reading and re-transcoding them from the file on every token\n'
            '[ink-hip] expert codec classes over 24 layers: gate_up S_K 11 / SF4 0 / MX8 0 / other (GGUF or mixed) 13\n',
            engine='strata',
            is_moe=True,
        )
        self.assertEqual(strata_spill['residency_class'], 'host_offloaded')
        self.assertEqual(strata_spill['placement']['experts_device']['value'], 'host_tiered_offload')

    def test_strict_compare_rejects_missing_mandatory_but_allows_inapplicable_spec_draft(self):
        base = {
            'n_ctx': 36864, 'n_ctx_per_slot': 36864, 'n_parallel': 1,
            'flash_attn': 'enabled', 'type_k': 'f16', 'type_v': 'f16',
            'ctx_shift': False, 'cache_reuse': 0, 'spec_type': 'none', 'spec_draft': None,
        }
        prov = {k: 'observed' for k in base}
        prov['spec_draft'] = 'inapplicable'
        ok, diffs = compare_effective_configs(base, dict(base), strict=True, baseline_provenance=prov, candidate_provenance=prov)
        self.assertTrue(ok)
        self.assertEqual(diffs, [])

        # Missing mandatory field (None == None) fails in strict mode
        bad = dict(base, type_k=None)
        ok_bad, diffs_bad = compare_effective_configs(bad, dict(bad), strict=True)
        self.assertFalse(ok_bad)
        self.assertTrue(any(d['key'] == 'type_k' for d in diffs_bad))

        # Requested-only provenance fails in strict mode
        req_prov = dict(prov, cache_reuse='requested')
        ok_req, diffs_req = compare_effective_configs(base, dict(base), strict=True, baseline_provenance=prov, candidate_provenance=req_prov)
        self.assertFalse(ok_req)
        self.assertTrue(any(d['key'] == 'cache_reuse' for d in diffs_req))


class QualityGateHardeningTests(unittest.TestCase):
    def test_perplexity_uncertainty_parser_and_completeness_receipt(self):
        stock_stdout = (
            '   1     6.4210 ±    0.0300     0.00171 ±    0.00010     0.00400 ±    0.00010    0.120 ± 0.010 %   95.000 ± 0.500 %\n'
            'Mean PPL(Q)/PPL(base)         :   1.001712 ±   0.000100\n'
            'Mean KLD: 0.004000 ± 0.000100\n'
            'Same top p: 95.000 ± 0.500 %\n'
        )
        parsed = parse_llama_perplexity_kld(stock_stdout)
        self.assertAlmostEqual(parsed['top1_agreement'], 0.95, places=4)
        self.assertAlmostEqual(parsed['ppl_ratio'], 1.001712, places=5)
        self.assertEqual(parsed['completed_chunks'], 1)
        # 95% top1 agreement drops 5pp > 0.5pp => regressed!
        judged = judge_kld(parsed, require_complete=True)
        self.assertTrue(judged['regressed'])
        self.assertTrue(any('top-1' in r for r in judged['reasons']))

        # Missing metric or wrong scored_positions => incomplete under require_complete=True
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / 'c.txt'
            corpus.write_text('hello world\n')
            receipt = Path(tmp) / 'receipt.json'
            receipt.write_text(json.dumps({'scored_positions': 511, 'scored_manifest_sha256': 'a' * 64}))
            res_inc = run_kld_check(
                ['lp'], ['lp'], corpus, tmp,
                require_complete=True,
                expected_scored_positions=1022,
                expected_scored_manifest_sha256='a' * 64,
                receipt_path=receipt,
                runner=lambda cmd, timeout=1800: subprocess.CompletedProcess(
                    cmd, 0, 'Mean KLD: 0.0010\nSame top p: 99.900 ± 0.010 %\n', ''
                ),
            )
            self.assertEqual(res_inc['status'], 'incomplete')
            self.assertFalse(res_inc['passed'])
            self.assertTrue(res_inc['regressed'])

            # Matching receipt passes cleanly
            receipt.write_text(json.dumps({'scored_positions': 1022, 'scored_manifest_sha256': 'a' * 64}))
            res_ok = run_kld_check(
                ['lp'], ['lp'], corpus, tmp,
                require_complete=True,
                expected_scored_positions=1022,
                expected_scored_manifest_sha256='a' * 64,
                receipt_path=receipt,
                runner=lambda cmd, timeout=1800: subprocess.CompletedProcess(
                    cmd, 0, 'Mean KLD: 0.0010\nSame top p: 99.900 ± 0.010 %\n', ''
                ),
            )
            self.assertEqual(res_ok['status'], 'measured')
            self.assertTrue(res_ok['passed'])

    def test_nprobs_diagnostic_only_and_truncation_detected(self):
        b = [[{'top_logprobs': [{'token': 'a', 'logprob': -0.1}]}, {'top_logprobs': [{'token': 'b', 'logprob': -0.2}]}]]
        c = [[{'top_logprobs': [{'token': 'a', 'logprob': -0.1}]}]]
        res = compare_logprobs_nprobs(b, c)
        self.assertEqual(res['tier'], 'diagnostic_only')
        self.assertFalse(res['tier2_eligible'])
        self.assertTrue(res['truncated'])
        self.assertEqual(res['status'], 'incomplete')

    def test_niah_tier_lengths_exact_match_and_typed_json_suite(self):
        self.assertEqual(niah_lengths_for_ctx(36864), [8192, 32768])
        self.assertEqual(niah_lengths_for_ctx(65536), [8192, 32768, 64512])
        self.assertEqual(niah_lengths_for_ctx(131072), [8192, 32768, 65536, 128000])

        import re
        suite = {'depths': [0.5], 'context_lengths': [256]}
        noisy_rows = run_niah_matrix(
            lambda p: 'Sure! The code is ' + re.search(r'code is ([A-Z0-9]{8})\.', p).group(1) + '!',
            suite,
            exact_match=True,
        )
        self.assertFalse(noisy_rows[0]['passed'])

        exact_rows = run_niah_matrix(
            lambda p: re.search(r'code is ([A-Z0-9]{8})\.', p).group(1),
            suite,
            exact_match=True,
            tokenize_fn=lambda s: s.split(),
        )
        self.assertTrue(exact_rows[0]['passed'])
        self.assertGreater(exact_rows[0]['actual_tokens'], 0)

        # Typed JSON check rejects [true, 2, 3] and []!
        tool_suite = autobench.load_suite('tool-calling')
        bad_bool = execute_suite(tool_suite, query_fn=lambda p, m: {'text': '{"status":"ok","items":[true,2,3]}'})
        self.assertEqual(bad_bool['passed'], 0)
        bad_arr = execute_suite(tool_suite, query_fn=lambda p, m: {'text': '[]'})
        self.assertEqual(bad_arr['passed'], 0)
        good_obj = execute_suite(tool_suite, query_fn=lambda p, m: {'text': '{"status":"ok","items":[1,2,3]}'})
        self.assertEqual(good_obj['passed'], 1)


class ScreenCalibrationAndProfileIsolationTests(unittest.TestCase):
    def test_measure_screen_rejects_mismatched_target_length_and_hash(self):
        with patch('harness.screen.ArmMonitor') as mon:
            mon.return_value.__enter__.return_value.report.return_value = {}
            # Server returns 4078 tokens for declared target 4096 -> must fail in strict mode!
            def bad_len_measure(arm, label):
                return {'prefills': {'4096': {'samples': [{'timings': {
                    'prompt_n': 4078, 'cache_n': 0, 'predicted_n': 64,
                    'prompt_per_second': 1000.0, 'predicted_per_second': 80.0,
                }}]}}}
            with self.assertRaises(ValueError):
                measure_screen({}, bad_len_measure)

            # Prompt IDs hash mismatch fails timing_samples
            with self.assertRaises(ValueError):
                list(timing_samples(
                    {}, 4096, 1,
                    {'submitted_token_ids_sha256': 'wrong', 'timings': {'prompt_n': 4096, 'cache_n': 0, 'predicted_n': 64, 'prompt_per_second': 1000.0}},
                    expected_prompt_ids_sha256='expected',
                ))

    def test_calibration_isolated_by_kv_encoding_and_strict_quality_requires_all_arms(self):
        with tempfile.TemporaryDirectory() as tmp, patch('harness.screen.ArmMonitor') as mon:
            mon.return_value.__enter__.return_value.report.return_value = {}
            state = Path(tmp)
            env = {'platform_kind': 'wsl', 'gpu': {'name': 'RX 9070 XT', 'driver_version': '32.0'}}

            def run_once(rev, kv_type, cand_speed, quality=None, strict_parity=False):
                job = {
                    'source': 'github.com/ggml-org/llama.cpp',
                    'release': {'revision': rev},
                    'profile': {
                        'profile_id': f'llama-qwen35-128k-{kv_type}',
                        'backend': 'rocm',
                        'context_size': 131072,
                        'kv_encoding': kv_type,
                        'strict_parity': strict_parity,
                        'baseline': {'revision': 'a' * 40, 'model_sha256': 'm' * 64},
                        'command': ['python3', 'adapters/gguf-model.py', 'run'],
                    },
                }
                def measure(arm, label):
                    t = {
                        'prompt_n': 4096, 'cache_n': 0, 'predicted_n': 64,
                        'prompt_per_second': 3000.0,
                        'predicted_per_second': 80.0 if arm == 'baseline' else cand_speed,
                    }
                    return {
                        'effective_config': {'n_ctx': 131072, 'type_k': kv_type, 'type_v': kv_type, 'flash_attn': 'enabled'},
                        'prefills': {'4096': {'samples': [{'timings': t}]}},
                    }
                res = measure_screen(job['profile'], measure)
                if quality is not None:
                    res['quality'] = quality
                evaluate_run(state, job, env, res)
                return res

            # Calibrate q4_0 A/A
            r_aa = run_once('a' * 40, 'q4_0', 80.0)
            self.assertEqual(r_aa['verdict'], 'inconclusive')
            reg_data = json.loads((state / 'noise-registry.json').read_text())
            self.assertTrue(any('pid=llama-qwen35-128k-q4_0' in k for k in reg_data))

            # An f16 A/B run must NOT inherit q4_0 calibration (different profile_id + contract hash)
            r_f16 = run_once('b' * 40, 'f16', 50.0)
            self.assertEqual(r_f16['quality_status'], 'unverified')
            # Under strict_parity=True, omitting candidate quality arm must invalidate the run!
            r_missing_q = run_once(
                'b' * 40, 'f16', 80.0,
                quality={'baseline': {'status': 'measured', 'scored': 2, 'passed': 2}},
                strict_parity=True,
            )
            self.assertEqual(r_missing_q['verdict'], 'invalid')
            self.assertIn('Missing required quality arm', r_missing_q['reason'])

    def test_profile_id_isolation_across_supersession_enqueue_calibrate_bisect_history_and_leaderboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = autobench.open_db(root / 'state.sqlite')
            self.addCleanup(db.close)
            p1 = {
                'profile_id': 'llama-qwen35-128k-f16',
                'source': r'github\.com/ggml-org/llama\.cpp',
                'watch': 'github.com/ggml-org/llama.cpp',
                'fixture': '/models/Qwen3.5-9B-Q4_K_M.gguf',
                'context_size': 131072,
                'command': ['python3', 'adapters/gguf-model.py', 'run'],
                'baseline': {'revision': '0' * 40},
                'latest_only': True,
            }
            p2 = {
                'profile_id': 'llama-inkling2-q2kxl-32k-f16',
                'source': r'github\.com/ggml-org/llama\.cpp',
                'watch': 'github.com/ggml-org/llama.cpp',
                'fixture': '/models/Inkling-2-Mini-UD-Q2_K_XL.gguf',
                'context_size': 36864,
                'command': ['python3', 'adapters/gguf-model.py', 'run'],
                'baseline': {'revision': '0' * 40},
                'latest_only': True,
            }
            cfg = {'latest_only': True, 'profiles': [p1, p2]}

            # latest_only must NOT let p2 skip p1 even though source & command match!
            autobench.observe(db, 'github.com/ggml-org/llama.cpp', [{'revision': '1' * 40, 'label': 'v1'}], cfg)
            queued = db.execute("SELECT payload FROM jobs WHERE state='queued'").fetchall()
            self.assertEqual(len(queued), 2)

            # Ambiguous watch name fails; exact profile_id succeeds for enqueue & calibrate
            with self.assertRaises(SystemExit):
                autobench._select_runnable_profile(cfg, 'llama.cpp')
            self.assertEqual(autobench._select_runnable_profile(cfg, 'llama-inkling2-q2kxl-32k-f16')['context_size'], 36864)

            # Observe v2 -> skips v1 for BOTH profiles, then bisect on p1 must only pick p1's skipped job!
            autobench.observe(db, 'github.com/ggml-org/llama.cpp', [{'revision': '2' * 40, 'label': 'v2'}], cfg)
            p1_bad_job = {'source': 'github.com/ggml-org/llama.cpp', 'release': {'revision': '2' * 40, 'label': 'v2'}, 'profile': p1}
            mid_id = autobench.plan_bisect_step(db, p1_bad_job, 'slower')
            self.assertIsNotNone(mid_id)
            mid_payload = json.loads(db.execute('SELECT payload FROM jobs WHERE id=?', (mid_id,)).fetchone()[0])
            self.assertEqual(mid_payload['profile']['profile_id'], 'llama-qwen35-128k-f16')

            # ProfileHistory does not divide ratios across mismatched anchor or contract_hash
            hist = ProfileHistory(root / 'hist.json')
            hist.record_release(
                revision='1' * 40, label='v1', anchor_revision='a' * 40,
                metrics_ratio_vs_anchor={'decode': 1.10},
                profile_id='llama-qwen35-128k-f16', comparison_contract_hash='hash_q4',
            )
            e2 = hist.record_release(
                revision='2' * 40, label='v2', anchor_revision='a' * 40,
                metrics_ratio_vs_anchor={'decode': 0.95},
                profile_id='llama-qwen35-128k-f16', comparison_contract_hash='hash_f16',
            )
            self.assertEqual(e2['ratio_vs_previous'], {})

            # Leaderboard keeps separate ranked sessions and separate contract hashes distinct
            runs = root / 'runs'
            for idx, (exp_id, kv) in enumerate([('expA', 'f16'), ('expB', 'f16'), (None, 'q4_0')], 1):
                rdir = runs / f'job{idx}' / f'100{idx}'
                rdir.mkdir(parents=True)
                (rdir / 'job.json').write_text(json.dumps({
                    'source': 'github.com/ggml-org/llama.cpp',
                    'release': {'label': 'v1.2.0', 'revision': '2' * 40},
                    'profile': {'profile_id': 'llama-qwen35-128k-f16', 'fixture': '/m/Qwen3.5-9B-Q4_K_M.gguf', 'context_size': 131072, 'kv_encoding': kv, 'ranked_experiment_id': exp_id},
                }))
                (rdir / 'summary.json').write_text(json.dumps({
                    'status': 'inconclusive',
                    'host': {'gpu': 'RX 9070 XT'},
                    'result': {'verdict': 'inconclusive', 'ranked_experiment_id': exp_id},
                }))
                (rdir / 'benchmark-metrics.json').write_text(json.dumps({
                    'sections': [{'title': 'Decode', 'rows': [{'label': '4K', 'values': [80.0, 82.0]}]}]
                }))
            rows = leaderboard.collect(runs)
            self.assertEqual(len(rows), 3)

    def test_suite_revision_repeat_policy(self):
        self.assertEqual(reps_for_suite(130048, suite_revision=SUITE_REVISION_DEFAULT), (1, 3))
        self.assertEqual(reps_for_suite(130048, suite_revision=None), (1, 2))


if __name__ == '__main__':
    unittest.main()
