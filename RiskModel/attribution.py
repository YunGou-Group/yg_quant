"""Portfolio weights and decomposition on a single cross-section."""
from dataclasses import dataclass

import numpy as np

from .regression import Design


def signal_weights(signals, eligible, min_obs):
    """Equal-weight regression slope of returns on standardized signals."""
    valid = np.isfinite(signals) & eligible[:, None]
    count = valid.sum(axis=0)
    n = np.maximum(count, 1)
    mu = np.where(valid, signals, 0.).sum(axis=0, dtype=np.float64) / n
    dev = np.where(valid, signals - mu, 0.)
    sd = np.sqrt(np.einsum("ij,ij->j", dev, dev) / n)
    scale = np.where((count >= min_obs) & (sd > 1e-12), n * sd, np.nan)
    return dev / scale, count


@dataclass(frozen=True)
class Decomposition:
    exposure: np.ndarray
    contributions: np.ndarray
    specific: np.ndarray
    total: np.ndarray
    error: np.ndarray


def decompose(design: Design, returns, weights, coefficients):
    """Covered stocks only. Include intercept for non-zero net portfolios."""
    h = design.exposure(weights)
    legs = h * coefficients[:, None]
    specific = weights.T @ (returns - design.predict(coefficients))
    total = weights.T @ returns
    error = total - legs.sum(axis=0) - specific
    if np.any(np.abs(error) > 1e-10 * (1 + np.abs(total))):
        raise ArithmeticError("收益归因对账失败")
    return Decomposition(h, legs, specific, total, error)


def attribute_signals(design, returns, signals, fit, min_obs):
    """Original slope, joint-sample decomposition and sample diagnostics."""
    ok = np.isfinite(returns)
    covered = ok & design.valid_rows()
    y = signals[covered]
    w, count = signal_weights(y, np.ones(len(y), bool), min_obs)
    if np.array_equal(ok, covered):
        original = w.T @ returns[covered]
        full_count = count
    else:
        raw_w, full_count = signal_weights(signals, ok, min_obs)
        original = raw_w.T @ np.where(ok, returns, 0.)
    coverage = count / np.where(full_count > 0, full_count, np.nan)
    parts = decompose(design.take(covered), returns[covered], w, fit.coefficients)
    invalid = (count < min_obs) | ~np.isfinite(w.sum(axis=0)) | (not fit.valid)
    if invalid.any():
        # Empty matrix products return zero, which would imply a valid signal.
        for arr in (parts.total, parts.specific, parts.error, parts.contributions, parts.exposure):
            arr[..., invalid] = np.nan
    original[full_count < min_obs] = np.nan
    return original, parts, count, coverage
