"""Central statistical engine for Autobench (stdlib only).

Owns experimental block design (ABBA), noise registry, TOST equivalence /
superiority verdicts, Holm-Bonferroni multiplicity control, MDE calculation,
exact Mann-Whitney U (>=4 launches/arm), and hierarchical bootstrap CIs.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any

ALPHA_DEFAULT = 0.05
POWER_DEFAULT = 0.80
Z_975 = 1.959963984540054
Z_80 = 0.8416212335729143
MDE_Z_SUM = Z_975 + Z_80  # ~2.801585

# Canonical practical significance thresholds (delta)
DEFAULT_DELTAS: dict[str, dict[str, Any]] = {
    'decode': {'delta': 0.03, 'direction': 'higher'},
    'prefill': {'delta': 0.03, 'direction': 'higher'},
    'startup': {'delta': 0.05, 'direction': 'lower'},
    'itl_p95': {'delta': 0.05, 'direction': 'lower'},
    'ttft': {'delta': 0.05, 'direction': 'lower'},
    'vram_peak_mib': {'delta': 0.01, 'abs_floor': 128.0, 'direction': 'lower', 'one_sided': True},
    'rtf': {'delta': 0.05, 'direction': 'lower'},
    'first_audio': {'delta': 0.05, 'direction': 'lower'},
    'wer': {'delta': 0.02, 'direction': 'lower_abs'},
}

# Two-sided 95% Student-t critical values (alpha=0.05, p=0.975)
_T_TABLE_95: list[tuple[int, float]] = [
    (1, 12.7062), (2, 4.3027), (3, 3.1824), (4, 2.7764), (5, 2.5706),
    (6, 2.4469), (7, 2.3646), (8, 2.3060), (9, 2.2622), (10, 2.2281),
    (11, 2.2010), (12, 2.1788), (13, 2.1604), (14, 2.1448), (15, 2.1314),
    (16, 2.1199), (17, 2.1098), (18, 2.1009), (19, 2.0930), (20, 2.0860),
    (25, 2.0595), (30, 2.0423), (40, 2.0211), (60, 2.0003), (120, 1.9799),
]

CANONICAL_VERDICTS = frozenset({'faster', 'slower', 'no_change', 'inconclusive', 'invalid', 'blocked'})
ALL_VALID_VERDICTS = CANONICAL_VERDICTS | frozenset({'improved', 'regressed'})


def legacy_verdict(verdict: str) -> str:
    return {'faster': 'improved', 'slower': 'regressed', 'no_change': 'inconclusive'}.get(verdict, verdict)


def t_critical_95(df: int) -> float:
    """Two-sided 95% Student-t critical value for degrees of freedom >= 1."""
    if df <= 0:
        return float('inf')
    for k, val in _T_TABLE_95:
        if df == k:
            return val
        if df < k:
            prev_k, prev_v = _T_TABLE_95[_T_TABLE_95.index((k, val)) - 1]
            frac = (df - prev_k) / (k - prev_k)
            return prev_v + frac * (val - prev_v)
    return Z_975


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_two_sided_p(z: float) -> float:
    return max(0.0, min(1.0, 2.0 * (1.0 - norm_cdf(abs(z)))))


def iqr(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    s = sorted(values)
    q1 = _percentile(s, 0.25)
    q3 = _percentile(s, 0.75)
    return q3 - q1


def _percentile(sorted_vals: list[float], frac: float) -> float:
    pos = (len(sorted_vals) - 1) * frac
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def flag_outliers_mad(values: list[float], *, threshold: float = 5.0) -> list[int]:
    """Return indices of values > threshold * MAD from median. Never drops samples."""
    if len(values) < 3:
        return []
    med = statistics.median(values)
    devs = [abs(v - med) for v in values]
    mad = statistics.median(devs)
    if mad <= 0:
        return []
    scale = 1.4826 * mad
    return [i for i, v in enumerate(values) if abs(v - med) > threshold * scale]


def mann_whitney_u_exact(x: list[float], y: list[float]) -> dict[str, Any] | None:
    """Two-sided Mann-Whitney U test on launch-level values.

    Returns None if min(len(x), len(y)) < 4 (insufficient launches per arm).
    Uses exact DP distribution for n1+n2 <= 24 (no ties), or tie-corrected
    normal approximation otherwise.
    """
    n1, n2 = len(x), len(y)
    if min(n1, n2) < 4:
        return None
    combined = [(val, 0) for val in x] + [(val, 1) for val in y]
    combined.sort(key=lambda item: item[0])
    # Average ranks for ties
    ranks = [0.0] * len(combined)
    ties: list[int] = []
    i = 0
    while i < len(combined):
        j = i + 1
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_rank
        if j - i > 1:
            ties.append(j - i)
        i = j

    r1 = sum(ranks[idx] for idx, (_, grp) in enumerate(combined) if grp == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_stat = min(u1, u2)

    if not ties and n1 + n2 <= 24:
        # Exact DP: count ways to choose n1 items from {1..n1+n2} with U <= u_stat
        max_u = n1 * n2
        dp = [[0] * (max_u + 1) for _ in range(n1 + 1)]
        dp[0][0] = 1
        for k in range(1, n1 + n2 + 1):
            for a in range(min(k, n1), 0, -1):
                b = k - a
                if b > n2:
                    continue
                for u in range(b, max_u + 1):
                    dp[a][u] += dp[a - 1][u - b]
        total = math.comb(n1 + n2, n1)
        tail = sum(dp[n1][: int(math.floor(u_stat + 1e-9)) + 1])
        p_val = min(1.0, 2.0 * tail / total)
        return {'u': u_stat, 'p_value': p_val, 'method': 'exact'}

    mu = n1 * n2 / 2.0
    n = n1 + n2
    tie_corr = sum(t**3 - t for t in ties) / (n * (n - 1)) if ties and n > 1 else 0.0
    var = (n1 * n2 / 12.0) * ((n + 1) - tie_corr)
    if var <= 0:
        return {'u': u_stat, 'p_value': 1.0, 'method': 'normal_tie_zero_var'}
    z = (abs(u_stat - mu) - 0.5) / math.sqrt(var)
    return {'u': u_stat, 'p_value': norm_two_sided_p(max(0.0, z)), 'method': 'normal_approx'}


def hierarchical_bootstrap_ratio_ci(
    baseline_launches: list[list[float]],
    candidate_launches: list[list[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = ALPHA_DEFAULT,
) -> tuple[float, float]:
    """Hierarchical bootstrap: resample launches with replacement, then reps within launch."""
    rng = random.Random(seed)
    nb, nc = len(baseline_launches), len(candidate_launches)
    ratios: list[float] = []
    for _ in range(n_boot):
        b_meds = []
        for _ in range(nb):
            reps = baseline_launches[rng.randrange(nb)]
            drawn = [reps[rng.randrange(len(reps))] for _ in range(len(reps))]
            b_meds.append(statistics.median(drawn))
        c_meds = []
        for _ in range(nc):
            reps = candidate_launches[rng.randrange(nc)]
            drawn = [reps[rng.randrange(len(reps))] for _ in range(len(reps))]
            c_meds.append(statistics.median(drawn))
        b_g = math.exp(sum(math.log(max(v, 1e-12)) for v in b_meds) / len(b_meds))
        c_g = math.exp(sum(math.log(max(v, 1e-12)) for v in c_meds) / len(c_meds))
        ratios.append(c_g / b_g)
    ratios.sort()
    return _percentile(ratios, alpha / 2.0), _percentile(ratios, 1.0 - alpha / 2.0)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Return Holm-Bonferroni adjusted p-values for a mapping of key -> raw p."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def abba_design(blocks: int = 2, *, seed: int | None = None, cap: int = 6) -> dict[str, Any]:
    """Generate counterbalanced AB/BA launch sequence with recorded seed."""
    k = max(1, min(int(blocks), cap))
    if seed is None:
        seed = 42
    rng = random.Random(seed)
    # Pair consecutive blocks as AB + BA (or BA + AB), randomized per pair when seed varies
    order: list[dict[str, Any]] = []
    launch = 0
    for b in range(k):
        if b % 2 == 0:
            flip = bool(rng.getrandbits(1)) if seed != 42 else False
            pair = ('candidate', 'baseline') if flip else ('baseline', 'candidate')
        else:
            prev_first = order[-2]['arm']
            pair = ('candidate', 'baseline') if prev_first == 'baseline' else ('baseline', 'candidate')
        for arm in pair:
            launch += 1
            order.append({'launch': launch, 'block': b + 1, 'arm': arm})
    return {
        'blocks': k,
        'order': [item['arm'] for item in order],
        'schedule': order,
        'randomization_seed': seed,
        'cap': cap,
    }


SUITE_REVISION_DEFAULT = '2026.12-r2'


def reps_for_length(length: int | None) -> tuple[int, int]:
    """Return (warmup_reps, measured_reps) for legacy default policy. Never drops warmup or goes to 1 rep."""
    if length is not None and length >= 65536:
        return 1, 2
    return 1, 3


def reps_for_suite(
    length: int | None,
    *,
    suite_revision: str | None = None,
    repeats: int | None = None,
) -> tuple[int, int]:
    """Pin one explicit repeat policy per suite revision (2026.12-r2: 1 warmup + 3 repeats at all lengths)."""
    if repeats is not None:
        return 1, max(2, int(repeats))
    if suite_revision == SUITE_REVISION_DEFAULT:
        return 1, 3
    return reps_for_length(length)


FAST_SCREEN_LENGTHS = (4096, 16384, 32768)


def resolve_screening_tier(
    profile: dict[str, Any],
    *,
    tier: str | None = None,
) -> dict[str, Any]:
    """Resolve two-tier screening cadence ('fast' daily screen vs 'full' promotion ladder).

    - 'fast': up to 32K populated context ([4096, 16384, 32768] filtered to fit allocated ctx),
      1 warmup + 2 measured repeats (~5-8 min per arm).
    - 'full': complete profile prefill_lengths ladder (up to 127K), 1 warmup + 3 repeats
      under suite_revision 2026.12-r2.
    - 'short': legacy short smoke tier (512, 2048).
    """
    chosen = str(tier or profile.get('screening_tier') or 'full').strip().lower()
    ctx = int(profile.get('context_size', 131072))
    decode_tokens = int(profile.get('context_decode_tokens', 64))
    configured = [int(x) for x in (profile.get('prefill_lengths') or [])]

    if chosen == 'short':
        lengths = configured or [512, 2048]
        return {'tier': 'short', 'prefill_lengths': tuple(lengths), 'warmups': 1, 'reps': 2}
    if chosen == 'fast':
        if configured:
            fast_lens = [n for n in configured if n in FAST_SCREEN_LENGTHS and n + decode_tokens <= ctx]
            if not fast_lens:
                fast_lens = [n for n in configured if n <= 32768 and n + decode_tokens <= ctx]
        else:
            fast_lens = [n for n in FAST_SCREEN_LENGTHS if n + decode_tokens <= ctx]
        if not fast_lens:
            fast_lens = [min(4096, max(512, ctx - decode_tokens))]
        return {'tier': 'fast', 'prefill_lengths': tuple(fast_lens), 'warmups': 1, 'reps': 2}

    # 'full'
    full_lens = configured or [n for n in (4096, 8192, 16384, 32768, 65536, 130048) if n + decode_tokens <= ctx]
    warmups, reps = reps_for_suite(
        max(full_lens) if full_lens else None,
        suite_revision=profile.get('suite_revision'),
        repeats=profile.get('prefill_repeats'),
    )
    return {'tier': 'full', 'prefill_lengths': tuple(full_lens), 'warmups': warmups, 'reps': reps}


def should_escalate_to_full(verdict_block: dict[str, Any] | None) -> bool:
    """Return True when a fast-tier screen indicates a shift worthy of a full 128K ladder."""
    if not isinstance(verdict_block, dict):
        return False
    if verdict_block.get('escalate'):
        return True
    return str(verdict_block.get('overall') or '') in {'improved', 'regressed', 'faster', 'slower'}


def compute_mde(sigma_launch: float, k_blocks: int, *, alpha: float = ALPHA_DEFAULT, power: float = POWER_DEFAULT) -> float:
    """Minimum detectable relative effect (as fraction, e.g. 0.032 = 3.2%) for k blocks."""
    if k_blocks <= 0 or sigma_launch <= 0:
        return 0.0
    z_sum = MDE_Z_SUM if (abs(alpha - 0.05) < 1e-6 and abs(power - 0.80) < 1e-6) else MDE_Z_SUM
    log_mde = z_sum * math.sqrt(2.0) * sigma_launch / math.sqrt(k_blocks)
    return math.exp(log_mde) - 1.0


class NoiseRegistry:
    """Per-(host_fp, engine, model_sha, metric, length) launch-level sigma registry from A/A runs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.entries: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text())
                if isinstance(loaded, dict):
                    self.entries = loaded
            except (OSError, ValueError):
                self.entries = {}

    @staticmethod
    def fingerprint_hash(fp: dict[str, Any]) -> str:
        relevant = {
            k: fp.get(k)
            for k in (
                'platform_kind',
                'os_build',
                'driver_version',
                'gpu_name',
                'image_digest',
                'kernel',
            )
        }
        return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:16]

    @staticmethod
    def contract_namespace(
        *,
        profile_id: str | None = None,
        contract_hash: str | None = None,
        aa_build_sha: str | None = None,
    ) -> str:
        """Build a stable namespace suffix isolating A/A calibration across profiles, contracts, and builds."""
        parts = []
        if profile_id:
            parts.append(f'pid={profile_id}')
        if contract_hash:
            parts.append(f'cfg={contract_hash}')
        if aa_build_sha:
            parts.append(f'aa={aa_build_sha[:12]}')
        return '|'.join(parts)

    @staticmethod
    def make_key(host_fp: str, engine: str, model_sha: str, metric: str, length: int | None) -> str:
        return f'{host_fp}|{engine}|{model_sha or "any"}|{metric}|{length if length is not None else "none"}'

    def lookup(
        self,
        host_fp: str,
        engine: str,
        model_sha: str,
        metric: str,
        length: int | None,
        *,
        current_fingerprint: dict[str, Any] | None = None,
    ) -> tuple[float | None, bool]:
        """Return (sigma_launch, is_stale). Returns (None, False) if no entry exists."""
        key = self.make_key(host_fp, engine, model_sha, metric, length)
        entry = self.entries.get(key)
        if not entry:
            return None, False
        stale = False
        if current_fingerprint is not None and entry.get('fingerprint_details'):
            old_fp = entry['fingerprint_details']
            for field in ('driver_version', 'os_build', 'image_digest'):
                if current_fingerprint.get(field) and old_fp.get(field) and current_fingerprint[field] != old_fp[field]:
                    stale = True
                    break
        return float(entry['sigma_launch']), stale

    def record_aa_launch_medians(
        self,
        host_fp: str,
        engine: str,
        model_sha: str,
        metric: str,
        length: int | None,
        launch_medians: list[float],
        *,
        fingerprint_details: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Update sigma_launch from A/A launch medians (must have >= 2 positive values)."""
        vals = [v for v in launch_medians if v > 0]
        if len(vals) < 2:
            return None
        logs = [math.log(v) for v in vals]
        # Sample standard deviation in log space (unbiased for small n via c4/ddof=1)
        sigma = statistics.stdev(logs)
        key = self.make_key(host_fp, engine, model_sha, metric, length)
        prev = self.entries.get(key)
        if prev and not self._is_stale(prev, fingerprint_details):
            n_prev = int(prev.get('n_aa_runs', 1))
            # Pooled RMS update of sigma_launch
            pooled_var = (n_prev * float(prev['sigma_launch']) ** 2 + sigma**2) / (n_prev + 1)
            sigma = math.sqrt(pooled_var)
            n_runs = n_prev + 1
        else:
            n_runs = 1
        entry = {
            'sigma_launch': round(max(sigma, 1e-4), 6),
            'n_aa_runs': n_runs,
            'updated_at': datetime.now(timezone.utc).isoformat(),
            'fingerprint_details': fingerprint_details or {},
        }
        self.entries[key] = entry
        return entry

    @staticmethod
    def _is_stale(entry: dict[str, Any], current_fp: dict[str, Any] | None) -> bool:
        if not current_fp or not entry.get('fingerprint_details'):
            return False
        old = entry['fingerprint_details']
        return any(
            current_fp.get(f) and old.get(f) and current_fp[f] != old[f]
            for f in ('driver_version', 'os_build', 'image_digest')
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.entries, indent=2, sort_keys=True) + '\n')
        tmp.replace(self.path)


def _metric_policy(metric: str, baseline_median: float) -> tuple[float, str, bool]:
    low = metric.lower()
    for key, spec in DEFAULT_DELTAS.items():
        if key in low:
            delta = float(spec['delta'])
            if 'abs_floor' in spec and baseline_median > 0:
                delta = max(delta, float(spec['abs_floor']) / baseline_median)
            return delta, str(spec['direction']), bool(spec.get('one_sided', False))
    return 0.03, 'higher', False


def _default_primary_keys(keys: list[tuple[str, int | None]]) -> set[tuple[str, int | None]]:
    """Primary metrics: prefill@32K, decode@32K, prefill@128K when present; else all."""
    targets = set()
    for metric, length in keys:
        low = metric.lower()
        if length in (32768, 32000) and ('prefill' in low or 'decode' in low):
            targets.add((metric, length))
        elif length in (130048, 131072, 128000) and 'prefill' in low:
            targets.add((metric, length))
    return targets if targets else set(keys)


def evaluate_samples(
    samples: list[dict[str, Any]],
    *,
    noise_registry: NoiseRegistry | None = None,
    host_fp: str = 'default',
    engine: str = 'unknown',
    model_sha: str = 'any',
    current_fingerprint: dict[str, Any] | None = None,
    primary_metrics: set[tuple[str, int | None]] | None = None,
    alpha: float = ALPHA_DEFAULT,
    same_build: bool = False,
    effective_match: bool = True,
    contention_invalid: bool = False,
    quality_regressed: bool = False,
    headroom_regressed: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Part 5 raw samples[] and return canonical summary[] + verdict block."""
    if not effective_match:
        return {
            'summary': [],
            'verdict': {
                'overall': 'blocked',
                'primary': [],
                'reasons': ['Effective server config differed between baseline and candidate arms'],
                'mde_note': 'Not evaluated (blocked on effective config mismatch)',
                'escalate': False,
            },
        }
    if contention_invalid:
        return {
            'summary': [],
            'verdict': {
                'overall': 'invalid',
                'primary': [],
                'reasons': ['Arm invalidated by GPU contention / TDR / demotion / sentinel drift'],
                'mde_note': 'Not evaluated (invalidated by contention)',
                'escalate': False,
            },
        }

    # Group samples by (metric, length) -> arm -> launch -> list[value]
    grouped: dict[tuple[str, int | None], dict[str, dict[int, list[float]]]] = defaultdict(
        lambda: {'baseline': defaultdict(list), 'candidate': defaultdict(list)}
    )
    block_by_launch: dict[tuple[str, int], int] = {}
    for s in samples:
        arm = s.get('arm')
        if arm not in ('baseline', 'candidate'):
            continue
        val = s.get('value')
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            continue
        key = (str(s['metric']), s.get('length'))
        launch = int(s.get('launch', 1))
        grouped[key][arm][launch].append(float(val))
        if s.get('block') is not None:
            block_by_launch[(arm, launch)] = int(s['block'])

    all_keys = sorted(grouped.keys(), key=lambda kv: (kv[0], kv[1] if kv[1] is not None else -1))
    primaries = primary_metrics if primary_metrics is not None else _default_primary_keys(all_keys)

    raw_rows: list[dict[str, Any]] = []
    secondary_pvals: dict[str, float] = {}
    any_uncalibrated = False

    for metric, length in all_keys:
        b_launches_map = grouped[(metric, length)]['baseline']
        c_launches_map = grouped[(metric, length)]['candidate']
        if not b_launches_map or not c_launches_map:
            continue

        b_launch_ids = sorted(b_launches_map)
        c_launch_ids = sorted(c_launches_map)
        b_launch_meds = [statistics.median(b_launches_map[lid]) for lid in b_launch_ids]
        c_launch_meds = [statistics.median(c_launches_map[lid]) for lid in c_launch_ids]
        b_all = [v for lid in b_launch_ids for v in b_launches_map[lid]]
        c_all = [v for lid in c_launch_ids for v in c_launches_map[lid]]

        b_med = statistics.median(b_launch_meds)
        c_med = statistics.median(c_launch_meds)
        delta, direction, one_sided = _metric_policy(metric, b_med)

        # Pair by block when possible
        b_by_block = {block_by_launch.get(('baseline', lid), idx + 1): statistics.median(b_launches_map[lid])
                      for idx, lid in enumerate(b_launch_ids)}
        c_by_block = {block_by_launch.get(('candidate', lid), idx + 1): statistics.median(c_launches_map[lid])
                      for idx, lid in enumerate(c_launch_ids)}
        common_blocks = sorted(set(b_by_block) & set(c_by_block))
        if common_blocks:
            log_ratios = [math.log(c_by_block[b] / b_by_block[b]) for b in common_blocks]
            k_eff = len(common_blocks)
        else:
            log_ratios = [math.log(c_med / b_med)]
            k_eff = min(len(b_launch_meds), len(c_launch_meds))

        mean_log_ratio = sum(log_ratios) / len(log_ratios)
        ratio = math.exp(mean_log_ratio)

        # Estimate run-level launch sigma
        run_sigma_diff = statistics.stdev(log_ratios) if len(log_ratios) >= 2 else 0.0
        # Also pooled within-arm launch sigma
        arm_vars = []
        for meds in (b_launch_meds, c_launch_meds):
            if len(meds) >= 2:
                arm_vars.append(statistics.variance([math.log(v) for v in meds]))
        run_sigma_launch = math.sqrt(sum(arm_vars) / len(arm_vars)) if arm_vars else (run_sigma_diff / math.sqrt(2.0))

        reg_sigma: float | None = None
        reg_stale = False
        if noise_registry is not None:
            reg_sigma, reg_stale = noise_registry.lookup(
                host_fp, engine, model_sha, metric, length, current_fingerprint=current_fingerprint
            )

        mwu = mann_whitney_u_exact(b_launch_meds, c_launch_meds)
        n_b, n_c = len(b_launch_meds), len(c_launch_meds)

        if min(n_b, n_c) >= 5:
            ci_low, ci_high = hierarchical_bootstrap_ratio_ci(
                [b_launches_map[lid] for lid in b_launch_ids],
                [c_launches_map[lid] for lid in c_launch_ids],
                seed=seed,
                alpha=alpha,
            )
            ci_method = 'hierarchical_bootstrap'
            sigma_source = 'bootstrap'
            sigma_for_mde = max(run_sigma_launch, 1e-4)
            p_val = mwu['p_value'] if mwu else norm_two_sided_p(mean_log_ratio / max(run_sigma_diff / math.sqrt(k_eff), 1e-9))
        elif reg_sigma is not None and not reg_stale:
            inflated = reg_sigma * max(1.0, run_sigma_launch / reg_sigma) if run_sigma_launch > 0 else reg_sigma
            se = math.sqrt(2.0) * inflated / math.sqrt(max(1, k_eff))
            ci_low = math.exp(mean_log_ratio - Z_975 * se)
            ci_high = math.exp(mean_log_ratio + Z_975 * se)
            ci_method = 'z_registry'
            sigma_source = 'registry'
            sigma_for_mde = inflated
            p_val = norm_two_sided_p(mean_log_ratio / max(se, 1e-12))
        else:
            any_uncalibrated = True
            sigma_source = 'stale_registry' if reg_stale else 'uncalibrated'
            if len(log_ratios) >= 2 and run_sigma_diff > 0:
                se = run_sigma_diff / math.sqrt(len(log_ratios))
                tcrit = t_critical_95(len(log_ratios) - 1)
                ci_low = math.exp(mean_log_ratio - tcrit * se)
                ci_high = math.exp(mean_log_ratio + tcrit * se)
                ci_method = 't_uncalibrated'
                p_val = norm_two_sided_p(mean_log_ratio / max(se, 1e-12))
                sigma_for_mde = max(run_sigma_launch, run_sigma_diff / math.sqrt(2.0))
            else:
                ci_low, ci_high = 0.0, float('inf')
                ci_method = 'insufficient_replicates'
                p_val = 1.0
                sigma_for_mde = run_sigma_launch

        mde = compute_mde(sigma_for_mde, max(1, k_eff), alpha=alpha)
        is_primary = (metric, length) in primaries
        row_id = f'{metric}@{length}'
        if not is_primary:
            secondary_pvals[row_id] = p_val

        raw_rows.append({
            '_row_id': row_id,
            '_direction': direction,
            '_one_sided': one_sided,
            'metric': metric,
            'length': length,
            'primary': is_primary,
            'baseline': {
                'median': round(b_med, 4),
                'iqr': round(iqr(b_all), 4),
                'n_launches': n_b,
                'n_samples': len(b_all),
                'outlier_indices': flag_outliers_mad(b_all),
            },
            'candidate': {
                'median': round(c_med, 4),
                'iqr': round(iqr(c_all), 4),
                'n_launches': n_c,
                'n_samples': len(c_all),
                'outlier_indices': flag_outliers_mad(c_all),
            },
            'ratio': round(ratio, 5),
            'ci_low': round(ci_low, 5) if math.isfinite(ci_low) else None,
            'ci_high': round(ci_high, 5) if math.isfinite(ci_high) else None,
            'ci_method': ci_method,
            'sigma_source': sigma_source,
            'p_value': round(p_val, 6),
            'mwu': mwu,
            'mde': round(mde, 5),
            'delta_threshold': round(delta, 5),
        })

    adj_secondary = holm_bonferroni(secondary_pvals)
    summary_rows: list[dict[str, Any]] = []
    primary_statuses: list[str] = []
    any_slower = False
    any_faster = False
    reasons: list[str] = []

    for row in raw_rows:
        row_id = row.pop('_row_id')
        direction = row.pop('_direction')
        one_sided = row.pop('_one_sided')
        p_adj = row['p_value'] if row['primary'] else adj_secondary.get(row_id, row['p_value'])
        row['p_adjusted'] = round(p_adj, 6)

        ci_lo = row['ci_low']
        ci_hi = row['ci_high']
        ratio = row['ratio']
        delta = row['delta_threshold']

        if ci_lo is None or ci_hi is None or row['sigma_source'] in ('uncalibrated', 'stale_registry'):
            status = 'inconclusive'
        elif direction == 'higher':
            if ci_lo > 1.0 and ratio >= 1.0 + delta and p_adj <= alpha:
                status = 'faster'
            elif ci_hi < 1.0 and ratio <= 1.0 - delta and p_adj <= alpha:
                status = 'slower'
            elif ci_lo >= 1.0 - delta and ci_hi <= 1.0 + delta:
                status = 'no_change'
            else:
                status = 'inconclusive'
        else:  # lower is better
            if (not one_sided) and ci_hi < 1.0 and ratio <= 1.0 - delta and p_adj <= alpha:
                status = 'faster'
            elif ci_lo > 1.0 and ratio >= 1.0 + delta and p_adj <= alpha:
                status = 'slower'
            elif (one_sided and ci_hi <= 1.0 + delta) or (ci_lo >= 1.0 - delta and ci_hi <= 1.0 + delta):
                status = 'no_change'
            else:
                status = 'inconclusive'

        row['status'] = status
        summary_rows.append(row)
        label = f"{row['metric']}@{row['length']}" if row['length'] is not None else row['metric']
        pct = (ratio - 1.0) * 100.0
        if row['primary']:
            primary_statuses.append(status)
        if status == 'slower':
            any_slower = True
            reasons.append(f'{label} slower ({pct:+.1f}%, p_adj={p_adj:.4f})')
        elif status == 'faster' and row['primary']:
            any_faster = True
            reasons.append(f'{label} faster ({pct:+.1f}%, p_adj={p_adj:.4f})')

    if quality_regressed:
        reasons.append('candidate regressed quality check while baseline passed')
    if headroom_regressed:
        reasons.append('candidate failed memory headroom check while baseline passed')

    if same_build:
        overall = 'inconclusive'
        reasons = ['Same-build A/A calibration run.']
        escalate = False
    elif quality_regressed or headroom_regressed or any_slower:
        overall = 'slower'
        escalate = False
    elif any_uncalibrated:
        overall = 'inconclusive'
        reasons.append('uncalibrated (no fresh A/A noise registry entry; run autobench calibrate)')
        escalate = True
    elif any_faster:
        overall = 'faster'
        escalate = False
    elif primary_statuses and all(s == 'no_change' for s in primary_statuses):
        overall = 'no_change'
        escalate = False
    else:
        overall = 'inconclusive'
        escalate = True

    primary_mdes = [r['mde'] for r in summary_rows if r['primary'] and r['mde'] > 0]
    max_mde = max(primary_mdes) * 100.0 if primary_mdes else None
    mde_note = f'Primary max MDE: {max_mde:.1f}% (alpha={alpha}, power={POWER_DEFAULT:.0%})' if max_mde is not None else 'MDE unavailable'

    return {
        'summary': summary_rows,
        'verdict': {
            'overall': overall,
            'primary': [
                {'metric': r['metric'], 'length': r['length'], 'ratio': r['ratio'], 'status': r['status'], 'mde': r['mde']}
                for r in summary_rows if r['primary']
            ],
            'reasons': reasons or [f'No significant primary change ({mde_note})'],
            'mde_note': mde_note,
            'escalate': escalate,
        },
    }
