"""One date only. Input shape is (symbols,) or (symbols, factors)."""
import numpy as np


def _inputs(values, mask):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim not in (1, 2):
        raise ValueError("截面输入须为 N 或 N×K")
    eligible = np.ones(len(x), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if eligible.shape != (len(x),):
        raise ValueError("mask 长度须等于股票数")
    return x, eligible


def _columns(values, mask, transform):
    x, eligible = _inputs(values, mask)
    out = np.full_like(x, np.nan)
    if not x.size:
        return out
    for src, dst in zip(x.reshape(len(x), -1).T, out.reshape(len(x), -1).T):
        ok = eligible & np.isfinite(src)
        if ok.any():
            dst[ok] = transform(src[ok])
    return out


def zscore(values, mask=None):
    def standardize(v):
        sd = v.std()
        return (v - v.mean()) / sd if sd >= 1e-12 else 0.
    return _columns(values, mask, standardize)


def mad(values, mask=None, *, n=3.0):
    """Clip at median ± n scaled MAD. Leave zero-dispersion inputs intact."""
    if n < 0:
        raise ValueError("n 必须非负")

    def clip(v):
        mid = np.median(v)
        scale = 1.4826 * np.median(np.abs(v - mid))
        return np.clip(v, mid - n * scale, mid + n * scale) if scale else v
    return _columns(values, mask, clip)


def quantile(values, mask=None, *, lower=.01, upper=.99):
    if not 0 <= lower <= upper <= 1:
        raise ValueError("分位数须满足 0 <= lower <= upper <= 1")
    return _columns(values, mask, lambda v: np.clip(v, *np.quantile(v, (lower, upper))))


def rank_pct(values, mask=None):
    def rank(v):
        _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
        return ((counts.cumsum() - (counts - 1) / 2) / len(v))[inverse]
    return _columns(values, mask, rank)


def fill(values, mask=None, *, method, value=0., industry=None):
    """Missing industry medians stay missing. No implicit global fallback."""
    x, eligible = _inputs(values, mask)
    if method not in ("mean", "median", "constant", "industry_median"):
        raise ValueError(f"未知填充方法 {method}")
    out = np.full_like(x, np.nan)
    out[eligible] = x[eligible]
    out[~np.isfinite(out)] = np.nan
    groups = [eligible]
    if method == "industry_median":
        codes = np.asarray(industry, dtype=object)
        if codes.shape != eligible.shape:
            raise ValueError("行业长度须等于股票数")
        groups = [eligible & (codes == code) for code in dict.fromkeys(codes[eligible])
                  if code is not None and code == code and code != ""]
    if not x.size:
        return out
    for group in groups:
        for col in out.reshape(len(x), -1).T:
            valid = group & np.isfinite(col)
            if method == "constant":
                replacement = float(value)
            elif valid.any():
                replacement = np.mean(col[valid]) if method == "mean" else np.median(col[valid])
            else:
                continue
            col[group & ~valid] = replacement
    return out


def residualize(values, mask=None, *, exposures):
    x, eligible = _inputs(values, mask)
    design = np.column_stack((np.ones(len(x)), exposures)).astype(float)
    eligible = eligible & np.isfinite(design).all(axis=1)
    out = np.full_like(x, np.nan)
    if not x.size:
        return out
    for src, dst in zip(x.reshape(len(x), -1).T, out.reshape(len(x), -1).T):
        ok = eligible & np.isfinite(src)
        if ok.any():
            beta, _, rank, _ = np.linalg.lstsq(design[ok], src[ok], rcond=None)
            if ok.sum() > rank:
                dst[ok] = src[ok] - design[ok] @ beta
    return out


def valid_count(values, mask=None):
    x, eligible = _inputs(values, mask)
    return np.isfinite(x[eligible]).sum(axis=0)


def coverage(values, mask=None):
    x, eligible = _inputs(values, mask)
    return valid_count(x, eligible) / max(1, eligible.sum())
