from __future__ import annotations

import numpy as np


def bootstrap_ci(values, seed: int = 0, n_boot: int = 1000, alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return lo, hi


def rescue_fraction(ld_clean: float, ld_corrupt: float, ld_patched: float) -> float:
    denom = ld_clean - ld_corrupt
    if abs(denom) < 1e-8:
        return float("nan")
    return (ld_patched - ld_corrupt) / denom

