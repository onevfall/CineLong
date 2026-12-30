"""Paired statistical inference for CineLong evaluation.

Provides:
  - Case-level paired bootstrap 95% CIs (default 10,000 resamples).
  - Exact two-sided paired sign-flip permutation test (n <= 16) and
    Monte-Carlo sign-flip permutation test (n > 16, default 100,000 resamples).
  - Family-wise Holm-Bonferroni step-down correction.

Every statistical test derives an independent deterministic RNG stream by
hashing ``(seed, metric, pair_id, stream_tag)`` with SHA-256, ensuring that
adding, removing, or reordering unrelated metrics or comparisons never perturbs
any other test's confidence interval or p-value.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_SEED = 20260922
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_MC_PERM_SAMPLES = 100_000
MAX_EXACT_PAIRS = 16


def independent_rng(
    seed: int = DEFAULT_SEED,
    metric: str = "",
    pair_id: str = "",
    stream_tag: str = "",
) -> np.random.Generator:
    """Create a deterministic per-test Generator independent of global call order."""
    key = f"{int(seed)}|{metric}|{pair_id}|{stream_tag}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    entropy = int.from_bytes(digest, "little")
    return np.random.default_rng(np.random.SeedSequence(entropy))


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
    metric: str = "",
    pair_id: str = "",
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return ``(mean, ci_lo, ci_hi)`` using percentile bootstrap over ``values``."""
    arr = np.asarray([float(v) for v in values if v is not None and not math.isnan(float(v))], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return None, None, None
    mean_val = float(arr.mean())
    if n == 1:
        return mean_val, mean_val, mean_val
    rng = independent_rng(seed=seed, metric=metric, pair_id=pair_id, stream_tag="bootstrap")
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_val, lo, hi


def sign_flip_permutation_test(
    deltas: Sequence[float],
    *,
    max_exact: int = MAX_EXACT_PAIRS,
    n_mc: int = DEFAULT_MC_PERM_SAMPLES,
    seed: int = DEFAULT_SEED,
    metric: str = "",
    pair_id: str = "",
) -> Tuple[float, str]:
    """Two-sided paired sign-flip permutation p-value.

    Uses exact enumeration of all ``2**n`` sign flips when ``n <= max_exact``
    and Monte-Carlo sampling with an independent deterministic RNG otherwise.
    """
    arr = np.asarray([float(d) for d in deltas], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float("nan"), "none"
    observed = abs(float(arr.mean()))
    tol = 1e-12 * max(1.0, observed)

    if n <= max_exact:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)), dtype=np.float64)
        perm_means = np.abs(signs @ arr) / n
        p_val = float(np.mean(perm_means >= observed - tol))
        return p_val, "exact"

    rng = independent_rng(seed=seed, metric=metric, pair_id=pair_id, stream_tag="signflip")
    extreme = 0
    chunk = 20_000
    for start in range(0, n_mc, chunk):
        k = min(chunk, n_mc - start)
        signs = rng.choice((-1.0, 1.0), size=(k, n))
        perm_means = np.abs(signs @ arr) / n
        extreme += int(np.sum(perm_means >= observed - tol))
    return float((extreme + 1) / (n_mc + 1)), "monte_carlo"


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Return Holm-Bonferroni step-down adjusted p-values preserving input order."""
    n = len(p_values)
    if n == 0:
        return []
    adjusted = [float("nan")] * n
    valid = [(i, float(p)) for i, p in enumerate(p_values) if p is not None and not math.isnan(float(p))]
    if not valid:
        return adjusted
    valid.sort(key=lambda item: (item[1], item[0]))
    m = len(valid)
    running = 0.0
    for rank, (orig_idx, p_val) in enumerate(valid):
        running = max(running, min(1.0, (m - rank) * p_val))
        adjusted[orig_idx] = running
    return adjusted


def apply_holm_inplace(entries: List[dict], p_key: str = "p_perm", out_key: str = "p_holm") -> None:
    """Apply Holm-Bonferroni adjustment across ``entries`` in place."""
    adjusted = holm_bonferroni([e.get(p_key, float("nan")) for e in entries])
    for entry, adj in zip(entries, adjusted):
        entry[out_key] = adj


def paired_comparison(
    arm_scores: Dict[str, float],
    ref_scores: Dict[str, float],
    *,
    metric: str,
    direction: str = "up",
    pair_id: str = "",
    seed: int = DEFAULT_SEED,
    n_resamples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    n_mc: int = DEFAULT_MC_PERM_SAMPLES,
) -> Optional[dict]:
    """Compute paired mean difference, 95% bootstrap CI, sign-flip p-value, and win rate."""
    common = sorted(
        c
        for c in (set(arm_scores) & set(ref_scores))
        if arm_scores[c] is not None
        and ref_scores[c] is not None
        and not math.isnan(float(arm_scores[c]))
        and not math.isnan(float(ref_scores[c]))
    )
    if not common:
        return None
    arm_vals = np.array([float(arm_scores[c]) for c in common], dtype=np.float64)
    ref_vals = np.array([float(ref_scores[c]) for c in common], dtype=np.float64)
    deltas = arm_vals - ref_vals

    mean_delta, ci_lo, ci_hi = bootstrap_ci(
        deltas,
        n_resamples=n_resamples,
        seed=seed,
        metric=metric,
        pair_id=pair_id,
    )
    p_perm, p_method = sign_flip_permutation_test(
        deltas,
        n_mc=n_mc,
        seed=seed,
        metric=metric,
        pair_id=pair_id,
    )
    sign = 1.0 if direction == "up" else -1.0
    wins = int(np.sum(sign * deltas > 0.0))
    ties = int(np.sum(deltas == 0.0))
    return {
        "metric": metric,
        "pair_id": pair_id,
        "direction": direction,
        "n_pairs": len(common),
        "arm_mean": float(arm_vals.mean()),
        "ref_mean": float(ref_vals.mean()),
        "delta": mean_delta,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_perm": p_perm,
        "p_method": p_method,
        "wins": wins,
        "ties": ties,
        "win_rate": float(wins / len(common)),
    }
