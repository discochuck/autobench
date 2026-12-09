"""Tests for Phase 4: KLD, n_probs logprob diff, greedy divergence, NIAH matrix, configurable grader."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

import autobench
from harness.quality import (
    QUALITY_NPROBS_PROMPTS,
    compare_logprobs_nprobs,
    corpus_sha256,
    greedy_first_divergence,
    parse_llama_perplexity_kld,
    run_kld_check,
    run_niah_matrix,
)

REPO = Path(__file__).resolve().parent


class QualityChecksTests(unittest.TestCase):
    def test_kld_parsing_and_regression_thresholds(self):
        sample_out = (
            'Final estimate: PPL = 6.4210 +/- 0.03\n'
            'Mean PPL(Q) = 6.4210\n'
            'Mean PPL(base) = 6.4100\n'
            'Mean KLD: 0.00120 +/- 0.00010\n'
            '99% quantile: 0.01450\n'
            'Same top p: 99.72% +/- 0.04%\n'
        )
        parsed = parse_llama_perplexity_kld(sample_out)
        self.assertAlmostEqual(parsed['kld_mean'], 0.0012, places=5)
        self.assertAlmostEqual(parsed['kld_p99'], 0.0145, places=5)
        self.assertAlmostEqual(parsed['top1_agreement'], 0.9972, places=4)
        self.assertAlmostEqual(parsed['ppl_ratio'], 6.421 / 6.41, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            corpus = REPO / 'suites' / 'kld-corpus.txt'
            self.assertEqual(len(corpus_sha256(corpus)), 64)

            def ok_runner(cmd, timeout=1800):
                return subprocess.CompletedProcess(cmd, 0, sample_out, '')

            res_ok = run_kld_check(['llama-perplexity'], ['llama-perplexity'], corpus, tmp, runner=ok_runner)
            self.assertEqual(res_ok['status'], 'measured')
            self.assertFalse(res_ok['regressed'])

            bad_out = sample_out.replace('0.00120', '0.01800').replace('99.72%', '98.10%')
            res_bad = run_kld_check(
                ['llama-perplexity'], ['llama-perplexity'], corpus, tmp,
                runner=lambda cmd, timeout=1800: subprocess.CompletedProcess(cmd, 0, bad_out, ''),
            )
            self.assertTrue(res_bad['regressed'])
            self.assertEqual(len(res_bad['reasons']), 2)

            # Missing binary marks unavailable instead of crashing
            res_missing = run_kld_check(
                ['llama-perplexity'], ['llama-perplexity'], corpus, tmp,
                runner=lambda cmd, timeout=1800: (_ for _ in ()).throw(FileNotFoundError('missing')),
            )
            self.assertEqual(res_missing['status'], 'unavailable')

    def test_nprobs_logprob_comparison_and_greedy_divergence(self):
        self.assertEqual(len(QUALITY_NPROBS_PROMPTS), 20)
        b_steps = [[{'top_logprobs': [{'token': 'def', 'logprob': -0.1}, {'token': 'class', 'logprob': -2.5}]}]]
        c_same = [[{'top_logprobs': [{'token': 'def', 'logprob': -0.11}, {'token': 'class', 'logprob': -2.48}]}]]
        c_diff = [[{'top_logprobs': [{'token': 'class', 'logprob': -0.2}, {'token': 'def', 'logprob': -1.9}]}]]

        ok = compare_logprobs_nprobs(b_steps, c_same)
        self.assertFalse(ok['regressed'])
        self.assertEqual(ok['top1_agreement'], 1.0)
        self.assertAlmostEqual(ok['mean_abs_delta_logprob'], 0.015, places=4)

        bad = compare_logprobs_nprobs(b_steps, c_diff)
        self.assertTrue(bad['regressed'])
        self.assertEqual(bad['top1_agreement'], 0.0)

        div = greedy_first_divergence(['hello world', 'alpha beta gamma'], ['hello world', 'alpha delta gamma'])
        self.assertTrue(div[0]['identical'])
        self.assertFalse(div[1]['identical'])
        self.assertEqual(div[1]['first_word_diff'], 1)

    def test_niah_matrix_executes_suite_depths_by_lengths(self):
        suite = autobench.load_suite('niah')
        small_suite = {**suite, 'context_lengths': [256, 512]}
        import re

        def oracle(prompt: str) -> str:
            m = re.search(r'verification code is ([A-Z0-9]{8})\.', prompt)
            return m.group(1) if m else ''

        rows = run_niah_matrix(oracle, small_suite)
        self.assertEqual(len(rows), 2 * len(small_suite['depths']))
        self.assertTrue(all(r['passed'] for r in rows))

    def test_unconfigured_quality_grader_returns_unavailable(self):
        spec = importlib.util.spec_from_file_location('gguf_mod', REPO / 'adapters' / 'gguf-model.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            res = mod.text_quality(None, None, Path(tmp), 'baseline', grader_image=None)
            self.assertEqual(res['status'], 'unavailable')


if __name__ == '__main__':
    unittest.main()
