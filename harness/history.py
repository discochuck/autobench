"""Historical tracking across releases: anchor ratios, CUSUM drift alarm, EWMA canary chart, re-anchoring."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any


class ProfileHistory:
    """Tracks release ratios vs a fixed anchor and vs the previous accepted release."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        self.data: dict[str, Any] = {
            'schema_version': 1,
            'anchor': None,
            'releases': [],
            'aa_canaries': [],
            'reanchors': [],
        }
        if self.path is not None and self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text())
                if isinstance(loaded, dict):
                    self.data.update(loaded)
            except (OSError, ValueError):
                pass

    def record_release(
        self,
        *,
        revision: str,
        label: str,
        anchor_revision: str,
        metrics_ratio_vs_anchor: dict[str, float],
        metrics_ci_vs_anchor: dict[str, tuple[float, float]] | None = None,
        verdict: str = 'no_change',
        delta_threshold: float = 0.03,
        profile_id: str | None = None,
        comparison_contract_hash: str | None = None,
    ) -> dict[str, Any]:
        if self.data['anchor'] is None:
            self.data['anchor'] = {'revision': anchor_revision, 'set_at': datetime.now(timezone.utc).isoformat()}
        # Only compute ratio_vs_previous against a previous entry sharing the same anchor and contract.
        comparable_prev = next(
            (
                rel for rel in reversed(self.data['releases'])
                if rel.get('anchor_revision') == anchor_revision
                and (comparison_contract_hash is None or rel.get('comparison_contract_hash') == comparison_contract_hash)
                and (profile_id is None or rel.get('profile_id') in (None, profile_id))
            ),
            None,
        )
        vs_prev: dict[str, float] = {}
        if comparable_prev:
            prev_ratios = comparable_prev.get('ratio_vs_anchor') or {}
            for k, r in metrics_ratio_vs_anchor.items():
                if prev_ratios.get(k):
                    vs_prev[k] = round(r / prev_ratios[k], 5)
        entry = {
            'at': datetime.now(timezone.utc).isoformat(),
            'revision': revision,
            'label': label,
            'anchor_revision': anchor_revision,
            'profile_id': profile_id,
            'comparison_contract_hash': comparison_contract_hash,
            'verdict': verdict,
            'ratio_vs_anchor': {k: round(v, 5) for k, v in metrics_ratio_vs_anchor.items()},
            'ci_vs_anchor': {k: [round(lo, 5), round(hi, 5)] for k, (lo, hi) in (metrics_ci_vs_anchor or {}).items()},
            'ratio_vs_previous': vs_prev,
        }
        self.data['releases'].append(entry)
        entry['cusum_alarms'] = self.cusum_alarms(
            delta=delta_threshold,
            anchor_revision=anchor_revision,
            comparison_contract_hash=comparison_contract_hash,
        )
        return entry

    def cusum_alarms(
        self,
        *,
        delta: float = 0.03,
        k_slack: float = 0.005,
        anchor_revision: str | None = None,
        comparison_contract_hash: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Two-sided CUSUM on anchor-relative log-ratios to catch gradual slow drift across releases."""
        by_metric: dict[str, list[float]] = {}
        for rel in self.data['releases']:
            if anchor_revision is not None and rel.get('anchor_revision') != anchor_revision:
                continue
            if comparison_contract_hash is not None and rel.get('comparison_contract_hash') != comparison_contract_hash:
                continue
            for m, r in (rel.get('ratio_vs_anchor') or {}).items():
                if isinstance(r, (int, float)) and r > 0:
                    by_metric.setdefault(m, []).append(math.log(r))
        alarms: dict[str, dict[str, Any]] = {}
        h_limit = math.log(1.0 + delta)
        for m, logs in by_metric.items():
            s_pos = 0.0
            s_neg = 0.0
            for x in logs:
                s_pos = max(0.0, s_pos + x - k_slack)
                s_neg = max(0.0, s_neg - x - k_slack)
            alarm = (s_pos >= h_limit) or (s_neg >= h_limit) or (abs(logs[-1]) >= h_limit)
            direction = 'slower' if (s_neg >= h_limit or logs[-1] <= -h_limit) else ('faster' if alarm else 'stable')
            alarms[m] = {
                'alarm': alarm,
                'direction': direction,
                'cusum_pos': round(s_pos, 5),
                'cusum_neg': round(s_neg, 5),
                'latest_log_ratio': round(logs[-1], 5),
                'threshold': round(h_limit, 5),
            }
        return alarms

    def record_aa_canary(
        self,
        *,
        metric: str,
        absolute_median: float,
        sigma_abs: float | None = None,
        lam: float = 0.3,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """EWMA control chart on anchor absolute medians to detect hardware/driver/OS drift."""
        history = [c for c in self.data['aa_canaries'] if c.get('metric') == metric]
        if not history:
            ewma = absolute_median
            target = absolute_median
            drift_alarm = False
        else:
            target = float(history[0]['target'])
            prev_ewma = float(history[-1]['ewma'])
            ewma = lam * absolute_median + (1.0 - lam) * prev_ewma
            sig = sigma_abs if sigma_abs and sigma_abs > 0 else max(target * 0.01, 1e-6)
            # Asymptotic EWMA std dev: sigma * sqrt(lam / (2 - lam))
            ewma_sd = sig * math.sqrt(lam / (2.0 - lam))
            drift_alarm = abs(ewma - target) > 3.0 * ewma_sd

        row = {
            'at': datetime.now(timezone.utc).isoformat(),
            'metric': metric,
            'absolute_median': round(absolute_median, 4),
            'target': round(target, 4),
            'ewma': round(ewma, 4),
            'environment_drift_alarm': drift_alarm,
            'metadata': metadata or {},
        }
        self.data['aa_canaries'].append(row)
        return row

    def reanchor(
        self,
        *,
        new_anchor_revision: str,
        overlap_ratios: dict[str, float],
        overlap_ci: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, Any]:
        """Chain old anchor to new anchor via an overlap session, propagating CI variance."""
        old_anchor = (self.data.get('anchor') or {}).get('revision')
        event = {
            'at': datetime.now(timezone.utc).isoformat(),
            'old_anchor': old_anchor,
            'new_anchor': new_anchor_revision,
            'overlap_ratios_new_over_old': {k: round(v, 5) for k, v in overlap_ratios.items()},
            'overlap_ci': {k: [round(lo, 5), round(hi, 5)] for k, (lo, hi) in (overlap_ci or {}).items()},
        }
        self.data['reanchors'].append(event)
        self.data['anchor'] = {'revision': new_anchor_revision, 'set_at': event['at']}
        # Re-express existing releases relative to new anchor (new = old_ratio / overlap_ratio)
        for rel in self.data['releases']:
            old_map = rel.get('ratio_vs_anchor') or {}
            old_cis = rel.get('ci_vs_anchor') or {}
            for m, ov in overlap_ratios.items():
                if m in old_map and ov > 0:
                    chained = old_map[m] / ov
                    old_map[m] = round(chained, 5)
                    if m in old_cis and overlap_ci and m in overlap_ci:
                        lo1, hi1 = old_cis[m]
                        lo2, hi2 = overlap_ci[m]
                        if lo1 > 0 and hi1 > 0 and lo2 > 0 and hi2 > 0:
                            hw1 = 0.5 * math.log(hi1 / lo1)
                            hw2 = 0.5 * math.log(hi2 / lo2)
                            hw = math.hypot(hw1, hw2)
                            old_cis[m] = [round(chained * math.exp(-hw), 5), round(chained * math.exp(hw), 5)]
        return event

    def save(self) -> None:
        if self.path is None:
            raise ValueError("In-memory history has no output path")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, indent=2) + '\n')
        tmp.replace(self.path)
