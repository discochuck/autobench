"""Disk-backed pinned prompt bank for deterministic token-ID reuse and text-API length calibration."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Callable

SCHEMA_VERSION = 1


def token_ids_sha256(token_ids: list[int]) -> str:
    """Canonical SHA-256 over a comma-separated sequence of integer token IDs."""
    return hashlib.sha256(','.join(str(int(t)) for t in token_ids).encode('ascii')).hexdigest()


def _safe_key(raw: str) -> str:
    cleaned = re.sub(r'[^a-zA-Z0-9._-]+', '_', str(raw or 'default')).strip('_')
    return cleaned[:96] or 'default'


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write('\n')
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class PromptBank:
    """Persistent, digest-verified cache of exact token-ID prompts and calibrated text prompts."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    def _exact_path(self, tokenizer_key: str, length: int, variant: str = 'default') -> Path:
        return self.root / _safe_key(tokenizer_key) / f'exact-{int(length)}-{_safe_key(variant)}.json'

    def _calibrated_path(self, cache_key: str, target_length: int, variant: str = 'default') -> Path:
        return self.root / _safe_key(cache_key) / f'calibrated-{int(target_length)}-{_safe_key(variant)}.json'

    def get_or_build_token_ids(
        self,
        tokenizer_key: str,
        length: int,
        build_fn: Callable[[int], list[int]],
        *,
        variant: str = 'default',
        metadata: dict[str, Any] | None = None,
    ) -> tuple[list[int], str, bool]:
        """Return (token_ids, sha256, cache_hit) for an exact pinned input length."""
        target = int(length)
        path = self._exact_path(tokenizer_key, target, variant=variant)
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                toks = data.get('token_ids')
                sha = data.get('token_ids_sha256')
                if (
                    data.get('schema_version') == SCHEMA_VERSION
                    and isinstance(toks, list)
                    and len(toks) == target
                    and all(isinstance(t, int) and not isinstance(t, bool) for t in toks)
                    and sha == token_ids_sha256(toks)
                ):
                    return toks, sha, True
            except (OSError, ValueError, TypeError):
                pass

        toks = [int(t) for t in build_fn(target)]
        if len(toks) != target:
            raise ValueError(f'Prompt builder produced {len(toks)} tokens, expected exact {target}')
        sha = token_ids_sha256(toks)
        _atomic_write_json(path, {
            'schema_version': SCHEMA_VERSION,
            'tokenizer_key': tokenizer_key,
            'variant': variant,
            'length': target,
            'token_ids_sha256': sha,
            'metadata': metadata or {},
            'token_ids': toks,
        })
        return toks, sha, False

    def get_or_build_calibrated_text(
        self,
        cache_key: str,
        target_length: int,
        text_fn: Callable[[int], str],
        measure_tokens_fn: Callable[[str], int],
        *,
        variant: str = 'default',
        tolerance_frac: float = 0.015,
        max_iters: int = 8,
    ) -> dict[str, Any]:
        """Binary-search a text prompt whose engine-measured token count is within tolerance of target."""
        target = int(target_length)
        tol = max(32, int(round(target * tolerance_frac)))
        path = self._calibrated_path(cache_key, target, variant=variant)
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                if (
                    data.get('schema_version') == SCHEMA_VERSION
                    and isinstance(data.get('prompt'), str)
                    and isinstance(data.get('measured_tokens'), int)
                    and abs(int(data['measured_tokens']) - target) <= tol
                ):
                    return dict(data, cache_hit=True)
            except (OSError, ValueError, TypeError):
                pass

        # Phase 1: proportional probe to bracket target cleanly
        lo_est = max(64, int(target * 0.5))
        hi_est = int(target * 2.0)
        est = target
        best: dict[str, Any] | None = None
        seen_bounds: list[tuple[int, int]] = []

        for _ in range(max_iters):
            prompt = text_fn(est)
            measured = int(measure_tokens_fn(prompt))
            err = abs(measured - target)
            if best is None or err < abs(best['measured_tokens'] - target):
                best = {
                    'prompt': prompt,
                    'estimate_arg': est,
                    'measured_tokens': measured,
                    'target_tokens': target,
                    'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
                }
            if err <= tol:
                break
            seen_bounds.append((est, measured))
            if measured < target:
                lo_est = max(lo_est, est)
                if measured > 0:
                    ratio_est = max(est + 1, int(round(est * (target / measured))))
                else:
                    ratio_est = est * 2
                # If we already have an upper bracket, bisect toward it; otherwise extrapolate upward
                upper = [e for e, m in seen_bounds if m > target]
                if upper:
                    hi_est = min(upper)
                    est = (lo_est + hi_est) // 2
                else:
                    est = min(int(target * 4), ratio_est)
                    hi_est = max(hi_est, est)
            else:
                hi_est = min(hi_est, est)
                lower = [e for e, m in seen_bounds if m < target]
                if lower:
                    lo_est = max(lower)
                    est = (lo_est + hi_est) // 2
                else:
                    est = max(32, int(round(est * (target / max(1, measured)))))
                    lo_est = min(lo_est, est)
            if est == seen_bounds[-1][0]:
                break

        assert best is not None
        record = {
            'schema_version': SCHEMA_VERSION,
            'cache_key': cache_key,
            'variant': variant,
            'tolerance_tokens': tol,
            'within_tolerance': abs(best['measured_tokens'] - target) <= tol,
            **best,
        }
        _atomic_write_json(path, record)
        return dict(record, cache_hit=False)
